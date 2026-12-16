use super::common::{
    CommittedStreamFailureCause, ResponseRetryPolicy, RouteAttemptLoggingContext,
    RouteAttemptResult, is_client_disconnect_error,
};
use super::probe::{
    append_capsule_nonce_headers, append_mesh_request_id_header, append_mesh_served_by_header,
};
use super::routing::served_model_headers_for_mesh_peer;
use super::served_model_headers::ServedModelHeaders;
use crate::logging::{OpenAiRouteObserver, OpenAiStreamArtifactCapture};
use crate::mesh;
use crate::network::openai::client_stream::ClientStream;
use crate::network::openai::request_normalize::ResponseAdapter;
use crate::plugin::openai_exchange::ExchangeOutputDigests;
use futures_util::StreamExt;
use mesh_llm_events::logging::events::TokenUsage;
use mesh_llm_events::logging::identifiers::RequestId;
use skippy_inference_api::generation::GenerationRequest;
use skippy_inference_api::router::InferenceFrontendConfig;
use skippy_inference_api::{
    CancellationToken, ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse,
    InferenceBackend, InferenceError, InferenceErrorKind, InferenceRequestClass,
    InferenceRequestContext, InferenceRequestTier, InferenceSessionStream, Usage,
    capsule_id_is_valid, completion_id, now_unix_secs, set_chat_skippy_hooks_enabled,
};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::sync::watch;

struct CancelOnDrop(CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

struct ParsedLocalChatRequest {
    chat: ChatCompletionRequest,
    obfuscate: bool,
    client_nonce: Option<String>,
    nonce_origin: Option<String>,
}

/// Route an eligible local `POST /v1/chat/completions` request directly to the
/// in-process [`InferenceBackend`] over a Tokio stream, bypassing the loopback
/// TCP/Axum hop. Returns `None` when the request must fall back to the legacy
/// loopback path.
pub(super) async fn try_route_local_streaming(
    node: &mesh::Node,
    tcp_stream: &mut ClientStream,
    port: u16,
    model: Option<&str>,
    prefetched: &[u8],
    logging: RouteAttemptLoggingContext<'_>,
) -> Option<RouteAttemptResult> {
    if !is_eligible_surface(tcp_stream, &logging) {
        return None;
    }
    let parsed = parse_eligible_chat_request(prefetched)?;

    let private_scope = mesh::current_private_scope();
    let private = private_scope.is_some();
    if let Some(scope) = &private_scope
        && !node.local_in_private_scope(scope)
    {
        return Some(RouteAttemptResult::RetryableUnavailable);
    }

    // Fall back to `acquire_local_attempt_upstream` when cold managed reload is required.
    let Ok(instance_guard) = node.begin_runtime_instance_request(port).await else {
        return None;
    };
    let target_model = model.unwrap_or(parsed.chat.model.as_str());
    let backend = node.native_backend_for_port(target_model, port).await?;
    if let Some(policy) = backend.http_exchange_policy()
        && policy.is_enabled().await
    {
        return None;
    }
    let _instance_guard = instance_guard;
    let _inflight = node.begin_inflight_request();

    let served_model = served_model_headers_for_mesh_peer(node, tcp_stream, model, port).await;
    let is_streaming = parsed.chat.stream;
    let include_usage = parsed.chat.include_usage();
    let request_model = parsed.chat.model.clone();
    let context = build_request_context(logging.request_id, private, is_streaming);
    let _cancel = CancelOnDrop(context.cancellation_token());

    let mut generation_request = GenerationRequest::from(parsed.chat);
    if private {
        set_chat_skippy_hooks_enabled(&mut generation_request, false);
    }

    if is_streaming {
        Some(
            execute_streaming(
                backend,
                tcp_stream,
                generation_request,
                context,
                StreamingExecMeta {
                    model,
                    request_model,
                    include_usage,
                    obfuscate: parsed.obfuscate,
                    request_id: logging.request_id,
                    served_by: logging.served_by,
                    served_model: served_model.as_ref(),
                    client_nonce: parsed.client_nonce.as_deref(),
                    nonce_origin: parsed.nonce_origin.as_deref(),
                    retry_policy: logging.retry_policy,
                    route_observer: logging.route_observer,
                },
            )
            .await,
        )
    } else {
        Some(
            execute_non_streaming(
                backend,
                tcp_stream,
                generation_request,
                context,
                NonStreamingExecMeta {
                    request_id: logging.request_id,
                    served_by: logging.served_by,
                    served_model: served_model.as_ref(),
                    client_nonce: parsed.client_nonce.as_deref(),
                    nonce_origin: parsed.nonce_origin.as_deref(),
                    retry_policy: logging.retry_policy,
                    route_observer: logging.route_observer,
                },
            )
            .await,
        )
    }
}

struct StreamingExecMeta<'a> {
    model: Option<&'a str>,
    request_model: String,
    include_usage: bool,
    obfuscate: bool,
    request_id: RequestId,
    served_by: Option<&'a str>,
    served_model: Option<&'a ServedModelHeaders>,
    client_nonce: Option<&'a str>,
    nonce_origin: Option<&'a str>,
    retry_policy: ResponseRetryPolicy,
    route_observer: OpenAiRouteObserver<'a>,
}

struct NonStreamingExecMeta<'a> {
    request_id: RequestId,
    served_by: Option<&'a str>,
    served_model: Option<&'a ServedModelHeaders>,
    client_nonce: Option<&'a str>,
    nonce_origin: Option<&'a str>,
    retry_policy: ResponseRetryPolicy,
    route_observer: OpenAiRouteObserver<'a>,
}

struct ResponseHeadMeta<'a> {
    request_id: RequestId,
    served_by: Option<&'a str>,
    served_model: Option<&'a ServedModelHeaders>,
    client_nonce: Option<&'a str>,
    nonce_origin: Option<&'a str>,
    capsule_id: Option<&'a str>,
    exchange_id: Option<&'a str>,
    retry_after_secs: Option<u64>,
}

fn is_eligible_surface(
    tcp_stream: &ClientStream,
    logging: &RouteAttemptLoggingContext<'_>,
) -> bool {
    logging.response_adapter == ResponseAdapter::None
        && logging.responses_turn.is_none()
        && logging.receipt_audit.is_none()
        && logging.peer_served_model_sink.is_none()
        && !tcp_stream.is_anthropic()
}

fn is_header_safe(value: &str) -> bool {
    !value.is_empty()
        && !value
            .bytes()
            .any(|b| b == b'\r' || b == b'\n' || b < 0x20 || b == 0x7f)
}

fn is_json_content_type(value: &str) -> bool {
    value
        .split(';')
        .next()
        .map(str::trim)
        .is_some_and(|media_type| media_type.eq_ignore_ascii_case("application/json"))
}

fn parse_eligible_chat_request(prefetched: &[u8]) -> Option<ParsedLocalChatRequest> {
    let header_split = prefetched
        .windows(4)
        .position(|window| window == b"\r\n\r\n")?;
    let head = std::str::from_utf8(&prefetched[..header_split]).ok()?;
    let body = &prefetched[header_split + 4..];

    let mut lines = head.split("\r\n");
    let request_line = lines.next()?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?;
    let target = parts.next()?;
    let _version = parts.next()?;
    if parts.next().is_some()
        || method != "POST"
        || target.split('?').next() != Some("/v1/chat/completions")
    {
        return None;
    }

    let nonce_header = skippy_inference_api::lifecycle::CLIENT_NONCE_HEADER.as_str();
    let nonce_origin_header = skippy_inference_api::lifecycle::CLIENT_NONCE_ORIGIN_HEADER.as_str();
    let receipt_key_header = skippy_inference_api::RECEIPT_CLIENT_KEY_HEADER.as_str();

    let mut content_length = None;
    let mut is_json = false;
    let mut client_nonce = None;
    let mut nonce_origin = None;

    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let trimmed = value.trim();
        if name.eq_ignore_ascii_case("transfer-encoding")
            || name.eq_ignore_ascii_case(receipt_key_header)
            || name.eq_ignore_ascii_case("x-agent-session")
        {
            return None;
        }
        if name.eq_ignore_ascii_case("content-type") {
            if !is_json_content_type(trimmed) {
                return None;
            }
            is_json = true;
        } else if name.eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                return None;
            }
            content_length = Some(trimmed.parse::<usize>().ok()?);
        } else if name.eq_ignore_ascii_case(nonce_header) && is_header_safe(trimmed) {
            client_nonce = Some(trimmed.to_owned());
        } else if name.eq_ignore_ascii_case(nonce_origin_header) && is_header_safe(trimmed) {
            nonce_origin = Some(trimmed.to_owned());
        }
    }
    if !is_json || content_length != Some(body.len()) {
        return None;
    }

    let chat: ChatCompletionRequest = serde_json::from_slice(body).ok()?;
    if chat.n.unwrap_or(1) > 1
        || skippy_inference_api::chat::validate_chat_thinking(chat.extra.get("thinking")).is_err()
        || chat.validate().is_err()
    {
        return None;
    }
    let obfuscate = chat
        .stream_options
        .as_ref()
        .map(|options| options.include_obfuscation())
        .unwrap_or(true);

    Some(ParsedLocalChatRequest {
        chat,
        obfuscate,
        client_nonce,
        nonce_origin,
    })
}

fn build_request_context(
    request_id: RequestId,
    private: bool,
    is_streaming: bool,
) -> InferenceRequestContext {
    let tier = match mesh::request_tier::current_request_tier() {
        mesh::request_tier::InferenceRequestTier::Mesh => InferenceRequestTier::Mesh,
        mesh::request_tier::InferenceRequestTier::Trusted => InferenceRequestTier::Trusted,
        mesh::request_tier::InferenceRequestTier::Local => InferenceRequestTier::Local,
    };
    let ctx = InferenceRequestContext::with_request_id(skippy_inference_api::RequestId::from(
        request_id.as_uuid(),
    ))
    .with_request_class(InferenceRequestClass::new(tier, private));
    if is_streaming {
        ctx.with_stream_usage_observation()
    } else {
        ctx
    }
}

fn token_usage_from_skippy(usage: &Usage) -> TokenUsage {
    TokenUsage {
        prompt_tokens: Some(u64::from(usage.prompt_tokens)),
        cached_prompt_tokens: usage
            .prompt_tokens_details
            .as_ref()
            .map(|details| u64::from(details.cached_tokens)),
        completion_tokens: Some(u64::from(usage.completion_tokens)),
        total_tokens: Some(u64::from(usage.total_tokens)),
    }
}

async fn wait_stream_disconnect(
    tcp_stream: &ClientStream,
    capture_disconnect: &mut Option<watch::Receiver<bool>>,
) -> bool {
    if let Some(rx) = capture_disconnect.as_mut() {
        if *rx.borrow() {
            return true;
        }
        return match rx.changed().await {
            Ok(()) => *rx.borrow(),
            Err(_) => true,
        };
    }
    tcp_stream.wait_for_response_disconnect().await
}

async fn execute_streaming(
    backend: Arc<dyn InferenceBackend>,
    tcp_stream: &mut ClientStream,
    generation_request: GenerationRequest,
    context: InferenceRequestContext,
    meta: StreamingExecMeta<'_>,
) -> RouteAttemptResult {
    let exchange_id = context.exchange_id().filter(|id| is_header_safe(id));
    let timeout_dur = InferenceFrontendConfig::DEFAULT_BACKEND_TIMEOUT;
    let mut chunks = tokio::select! {
        biased;
        _ = tcp_stream.wait_for_response_disconnect() => {
            return RouteAttemptResult::ClientDisconnected;
        }
        started = tokio::time::timeout(
            timeout_dur,
            InferenceSessionStream::open_chat_stream(backend.as_ref(), generation_request, context),
        ) => {
            match started {
                Ok(Ok(stream)) => stream,
                Ok(Err(err)) => {
                    return handle_pre_commit_error(
                        tcp_stream,
                        &err,
                        ResponseHeadMeta {
                            request_id: meta.request_id,
                            served_by: meta.served_by,
                            served_model: None,
                            client_nonce: meta.client_nonce,
                            nonce_origin: meta.nonce_origin,
                            capsule_id: None,
                            exchange_id: exchange_id.as_deref(),
                            retry_after_secs: err.retry_after_secs(),
                        },
                        meta.retry_policy,
                        meta.route_observer,
                    )
                    .await;
                }
                Err(_) => {
                    let err = InferenceError::timeout("backend request timed out");
                    return handle_pre_commit_error(
                        tcp_stream,
                        &err,
                        ResponseHeadMeta {
                            request_id: meta.request_id,
                            served_by: meta.served_by,
                            served_model: None,
                            client_nonce: meta.client_nonce,
                            nonce_origin: meta.nonce_origin,
                            capsule_id: None,
                            exchange_id: exchange_id.as_deref(),
                            retry_after_secs: None,
                        },
                        meta.retry_policy,
                        meta.route_observer,
                    )
                    .await;
                }
            }
        }
    };

    if let Err(err) = write_sse_head(
        tcp_stream,
        ResponseHeadMeta {
            request_id: meta.request_id,
            served_by: meta.served_by,
            served_model: meta.served_model,
            client_nonce: meta.client_nonce,
            nonce_origin: meta.nonce_origin,
            capsule_id: None,
            exchange_id: exchange_id.as_deref(),
            retry_after_secs: None,
        },
    )
    .await
    {
        return committed_write_error_result(tcp_stream, &err);
    }

    let mut response_capture = meta.route_observer.begin_stream_response_capture();
    meta.route_observer.stream_started(meta.model);
    let stream_id = completion_id("chatcmpl");
    let created = now_unix_secs();
    let mut frame_buf = Vec::with_capacity(512);

    let mut role_chunk = ChatCompletionChunk::role(meta.request_model);
    role_chunk.id = stream_id.clone();
    role_chunk.created = created;
    role_chunk.emit_usage = meta.include_usage;
    if let Err(err) = write_sse_chunk_frame(
        tcp_stream,
        &mut frame_buf,
        &mut response_capture,
        &role_chunk,
        meta.obfuscate,
    )
    .await
    {
        meta.route_observer
            .abandon_stream_response_capture(response_capture);
        return committed_write_error_result(tcp_stream, &err);
    }

    pump_sse_chunks(
        tcp_stream,
        &mut chunks,
        &mut frame_buf,
        response_capture,
        &stream_id,
        created,
        meta.include_usage,
        meta.obfuscate,
        meta.route_observer,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn pump_sse_chunks(
    tcp_stream: &mut ClientStream,
    chunks: &mut skippy_inference_api::generation::GenerationEventStream,
    frame_buf: &mut Vec<u8>,
    mut response_capture: Option<OpenAiStreamArtifactCapture>,
    stream_id: &str,
    created: u64,
    include_usage: bool,
    obfuscate: bool,
    route_observer: OpenAiRouteObserver<'_>,
) -> RouteAttemptResult {
    let mut sent_first_token = false;
    let mut usage: Option<TokenUsage> = None;
    let mut capture_disconnect = tcp_stream.captured_response_disconnect();

    loop {
        let next = tokio::select! {
            biased;
            _ = wait_stream_disconnect(tcp_stream, &mut capture_disconnect) => {
                route_observer.abandon_stream_response_capture(response_capture);
                route_observer.stream_cancelled();
                return RouteAttemptResult::ClientDisconnected;
            }
            next = chunks.next() => next,
        };
        let Some(item) = next else {
            break;
        };
        let event = match item {
            Ok(event) => event,
            Err(err) => {
                return finish_mid_stream_error(
                    tcp_stream,
                    frame_buf,
                    response_capture,
                    route_observer,
                    &err,
                )
                .await;
            }
        };
        let mut chunk = ChatCompletionChunk::from(event);
        chunk.id = stream_id.to_owned();
        chunk.created = created;
        if let Some(chunk_usage) = chunk.usage.as_mut() {
            usage = Some(token_usage_from_skippy(chunk_usage));
            *chunk_usage = std::mem::take(chunk_usage).with_chat_details();
        }
        if !include_usage && chunk.usage.is_some() {
            continue;
        }
        chunk.emit_usage = include_usage;
        if let Err(err) = write_sse_chunk_frame(
            tcp_stream,
            frame_buf,
            &mut response_capture,
            &chunk,
            obfuscate,
        )
        .await
        {
            route_observer.abandon_stream_response_capture(response_capture);
            return committed_write_error_result(tcp_stream, &err);
        }
        if !sent_first_token {
            sent_first_token = true;
            route_observer.stream_first_token();
        } else {
            route_observer.stream_chunk();
        }
    }

    if let Some(capture) = response_capture.as_mut() {
        capture.push(b"data: [DONE]\n\n");
    }
    if let Err(err) = finish_sse_stream(tcp_stream).await {
        route_observer.abandon_stream_response_capture(response_capture);
        return committed_write_error_result(tcp_stream, &err);
    }
    route_observer.complete_stream_response_capture(response_capture);
    route_observer.stream_completed(usage);
    RouteAttemptResult::Delivered {
        status_code: 200,
        usage,
        cache_cost: None,
        output_digests: ExchangeOutputDigests::default(),
    }
}

async fn finish_mid_stream_error(
    tcp_stream: &mut ClientStream,
    frame_buf: &mut Vec<u8>,
    response_capture: Option<OpenAiStreamArtifactCapture>,
    route_observer: OpenAiRouteObserver<'_>,
    err: &InferenceError,
) -> RouteAttemptResult {
    route_observer.abandon_stream_response_capture(response_capture);
    frame_buf.clear();
    frame_buf.extend_from_slice(b"data: ");
    if serde_json::to_writer(&mut *frame_buf, &err.body()).is_ok() {
        frame_buf.extend_from_slice(b"\n\ndata: [DONE]\n\n");
        let _ = tcp_stream.write_all(frame_buf).await;
    } else {
        let _ = tcp_stream.write_all(b"data: [DONE]\n\n").await;
    }
    let _ = tcp_stream.flush().await;
    tcp_stream.record_exchange_outcome("backend_error");
    let _ = tcp_stream.shutdown().await;
    route_observer.stream_error("upstream_stream_error");
    RouteAttemptResult::CommittedStreamFailure {
        status_code: 200,
        cause: CommittedStreamFailureCause::BackendError,
    }
}

async fn execute_non_streaming(
    backend: Arc<dyn InferenceBackend>,
    tcp_stream: &mut ClientStream,
    generation_request: GenerationRequest,
    context: InferenceRequestContext,
    meta: NonStreamingExecMeta<'_>,
) -> RouteAttemptResult {
    let context_exchange_id = context.exchange_id().filter(|id| is_header_safe(id));
    let timeout_dur = InferenceFrontendConfig::DEFAULT_BACKEND_TIMEOUT;
    let response = tokio::select! {
        biased;
        _ = tcp_stream.wait_for_response_disconnect() => {
            return RouteAttemptResult::ClientDisconnected;
        }
        result = tokio::time::timeout(
            timeout_dur,
            InferenceSessionStream::complete_chat(backend.as_ref(), generation_request, context),
        ) => {
            match result {
                Ok(Ok(response)) => response,
                Ok(Err(err)) => {
                    return handle_pre_commit_error(
                        tcp_stream,
                        &err,
                        ResponseHeadMeta {
                            request_id: meta.request_id,
                            served_by: meta.served_by,
                            served_model: None,
                            client_nonce: meta.client_nonce,
                            nonce_origin: meta.nonce_origin,
                            capsule_id: None,
                            exchange_id: context_exchange_id.as_deref(),
                            retry_after_secs: err.retry_after_secs(),
                        },
                        meta.retry_policy,
                        meta.route_observer,
                    )
                    .await;
                }
                Err(_) => {
                    let err = InferenceError::timeout("backend request timed out");
                    return handle_pre_commit_error(
                        tcp_stream,
                        &err,
                        ResponseHeadMeta {
                            request_id: meta.request_id,
                            served_by: meta.served_by,
                            served_model: None,
                            client_nonce: meta.client_nonce,
                            nonce_origin: meta.nonce_origin,
                            capsule_id: None,
                            exchange_id: context_exchange_id.as_deref(),
                            retry_after_secs: None,
                        },
                        meta.retry_policy,
                        meta.route_observer,
                    )
                    .await;
                }
            }
        }
    };

    let chat_response = ChatCompletionResponse::from(response);
    let usage = Some(token_usage_from_skippy(&chat_response.usage));
    let capsule_id = chat_response
        .capsule_marker
        .as_ref()
        .map(|marker| marker.capsule_id.as_str())
        .filter(|id| capsule_id_is_valid(id));
    let response_exchange_id = chat_response
        .exchange_id
        .as_deref()
        .filter(|id| is_header_safe(id))
        .or(context_exchange_id.as_deref());

    let body = match serde_json::to_vec(&chat_response) {
        Ok(body) => body,
        Err(_) => {
            let err = InferenceError::internal("failed to serialize chat completion response");
            return write_json_error_response(
                tcp_stream,
                &err,
                ResponseHeadMeta {
                    request_id: meta.request_id,
                    served_by: meta.served_by,
                    served_model: None,
                    client_nonce: meta.client_nonce,
                    nonce_origin: meta.nonce_origin,
                    capsule_id: None,
                    exchange_id: response_exchange_id,
                    retry_after_secs: None,
                },
                meta.route_observer,
            )
            .await;
        }
    };

    if let Some(retry_result) = super::common::retryable_quality_result(&body, meta.retry_policy) {
        return retry_result;
    }

    let cache_cost = super::cache_cost::parse_cache_cost_from_json_body(&body);
    let output_digests = ExchangeOutputDigests::from_response_body(&body);

    if let Err(err) = write_json_response(
        tcp_stream,
        200,
        "OK",
        &body,
        ResponseHeadMeta {
            request_id: meta.request_id,
            served_by: meta.served_by,
            served_model: meta.served_model,
            client_nonce: meta.client_nonce,
            nonce_origin: meta.nonce_origin,
            capsule_id,
            exchange_id: response_exchange_id,
            retry_after_secs: None,
        },
    )
    .await
    {
        return committed_write_error_result(tcp_stream, &err);
    }

    meta.route_observer
        .capture_response_body(&body, Some("application/json"));
    meta.route_observer.inference_observation_first_output();
    RouteAttemptResult::Delivered {
        status_code: 200,
        usage,
        cache_cost,
        output_digests,
    }
}

async fn handle_pre_commit_error(
    tcp_stream: &mut ClientStream,
    err: &InferenceError,
    head: ResponseHeadMeta<'_>,
    retry_policy: ResponseRetryPolicy,
    route_observer: OpenAiRouteObserver<'_>,
) -> RouteAttemptResult {
    if err.status().as_u16() == 402 && retry_policy.availability {
        return RouteAttemptResult::RetryableGateUnsatisfied;
    }
    match err.kind() {
        InferenceErrorKind::Cancelled => return RouteAttemptResult::ClientDisconnected,
        InferenceErrorKind::RateLimit if retry_policy.availability => {
            return RouteAttemptResult::RetryableShedding {
                retry_after: Duration::from_secs(err.retry_after_secs().unwrap_or(2)),
            };
        }
        InferenceErrorKind::ServiceUnavailable | InferenceErrorKind::Timeout
            if retry_policy.availability =>
        {
            return RouteAttemptResult::RetryableUpstreamUnavailable;
        }
        InferenceErrorKind::ContextLengthExceeded if retry_policy.context_overflow => {
            return RouteAttemptResult::RetryableContextOverflow;
        }
        _ => {}
    }
    write_json_error_response(tcp_stream, err, head, route_observer).await
}

async fn write_json_error_response(
    tcp_stream: &mut ClientStream,
    err: &InferenceError,
    head: ResponseHeadMeta<'_>,
    route_observer: OpenAiRouteObserver<'_>,
) -> RouteAttemptResult {
    let status_code = err.status().as_u16();
    let reason = err.status().canonical_reason().unwrap_or("Error");
    let body = serde_json::to_vec(&err.body()).unwrap_or_else(|_| b"{}".to_vec());
    if let Err(write_err) = write_json_response(tcp_stream, status_code, reason, &body, head).await
    {
        return committed_write_error_result(tcp_stream, &write_err);
    }
    route_observer.capture_response_body(&body, Some("application/json"));
    let output_digests = ExchangeOutputDigests::from_response_body(&body);
    RouteAttemptResult::Delivered {
        status_code,
        usage: None,
        cache_cost: None,
        output_digests,
    }
}

fn append_extra_response_headers(head: &mut String, meta: &ResponseHeadMeta<'_>) {
    append_mesh_request_id_header(head, meta.request_id);
    append_mesh_served_by_header(head, meta.served_by);
    append_capsule_nonce_headers(head, meta.client_nonce, meta.nonce_origin);
    if let Some(capsule_id) = meta.capsule_id {
        head.push_str(&format!("x-capsule-id: {capsule_id}\r\n"));
    }
    if let Some(exchange_id) = meta.exchange_id {
        head.push_str(&format!("x-exchange-id: {exchange_id}\r\n"));
    }
    if let Some(secs) = meta.retry_after_secs {
        head.push_str(&format!("Retry-After: {secs}\r\n"));
    }
}

async fn write_sse_head(
    tcp_stream: &mut ClientStream,
    meta: ResponseHeadMeta<'_>,
) -> std::io::Result<()> {
    let mut head = String::from(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n",
    );
    append_extra_response_headers(&mut head, &meta);
    if let Some(served_model) = meta.served_model {
        served_model.append_to(&mut head);
    }
    head.push_str("\r\n");
    tcp_stream.write_all(head.as_bytes()).await?;
    tcp_stream.flush().await
}

async fn write_sse_chunk_frame(
    tcp_stream: &mut ClientStream,
    buf: &mut Vec<u8>,
    response_capture: &mut Option<OpenAiStreamArtifactCapture>,
    chunk: &ChatCompletionChunk,
    obfuscate: bool,
) -> std::io::Result<()> {
    buf.clear();
    buf.extend_from_slice(b"data: ");
    if obfuscate
        && let Ok(mut value) = serde_json::to_value(chunk)
        && skippy_inference_api::responses::pad_to_profile(&mut value)
    {
        serde_json::to_writer(&mut *buf, &value).map_err(std::io::Error::other)?;
    } else {
        serde_json::to_writer(&mut *buf, chunk).map_err(std::io::Error::other)?;
    }
    buf.extend_from_slice(b"\n\n");
    if let Some(capture) = response_capture.as_mut() {
        capture.push(buf);
    }
    tcp_stream.write_all(buf).await?;
    tcp_stream.flush().await
}

async fn finish_sse_stream(tcp_stream: &mut ClientStream) -> std::io::Result<()> {
    tcp_stream.write_all(b"data: [DONE]\n\n").await?;
    tcp_stream.flush().await?;
    tcp_stream.shutdown().await
}

async fn write_json_response(
    tcp_stream: &mut ClientStream,
    status_code: u16,
    reason: &str,
    body: &[u8],
    meta: ResponseHeadMeta<'_>,
) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {status_code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    append_extra_response_headers(&mut head, &meta);
    if let Some(served_model) = meta
        .served_model
        .filter(|_| (200..300).contains(&status_code))
    {
        served_model.append_to(&mut head);
    }
    head.push_str("\r\n");
    tcp_stream.write_all(head.as_bytes()).await?;
    tcp_stream.write_all(body).await?;
    tcp_stream.flush().await?;
    tcp_stream.shutdown().await
}

fn committed_write_error_result(
    tcp_stream: &mut ClientStream,
    err: &std::io::Error,
) -> RouteAttemptResult {
    tcp_stream.record_exchange_outcome("transport_error");
    tcp_stream
        .finish_wire_bytes(skippy_inference_api::wire_bytes::WireBytesIncomplete::TransportError);
    let anyhow_err = anyhow::Error::msg(err.to_string());
    if is_client_disconnect_error(&anyhow_err) {
        return RouteAttemptResult::ClientDisconnected;
    }
    RouteAttemptResult::CommittedStreamFailure {
        status_code: 200,
        cause: CommittedStreamFailureCause::Truncated,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logging::OpenAiLifecycleAttachment;
    use crate::network::request_trust::RequestTrust;
    use async_trait::async_trait;
    use futures_util::stream;
    use skippy_inference_api::generation::{
        GenerationEvent, GenerationEventStream, GenerationResponse,
    };
    use skippy_inference_api::http_exchange::{HttpExchangeAdmission, HttpExchangePolicy};
    use skippy_inference_api::{LocalStreamMode, ModelObject};
    use std::sync::Mutex;
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpListener;

    #[derive(Clone, Default)]
    struct RecordedCalls {
        stream_contexts: Arc<Mutex<Vec<InferenceRequestContext>>>,
        complete_contexts: Arc<Mutex<Vec<InferenceRequestContext>>>,
    }

    struct StubExchangePolicy;

    #[async_trait]
    impl HttpExchangePolicy for StubExchangePolicy {
        async fn is_enabled(&self) -> bool {
            true
        }

        async fn received(
            &self,
            _method: &str,
            _path: &str,
            _headers: &axum::http::HeaderMap,
            _body: &[u8],
            _request_id: skippy_inference_api::RequestId,
        ) -> HttpExchangeAdmission {
            HttpExchangeAdmission::default()
        }
    }

    struct MockBackend {
        calls: RecordedCalls,
        hold_open_after_first: bool,
        with_exchange_policy: bool,
    }

    #[async_trait]
    impl InferenceBackend for MockBackend {
        async fn models(&self) -> skippy_inference_api::InferenceResult<Vec<ModelObject>> {
            Ok(vec![ModelObject::new("mock-model")])
        }

        async fn chat_completion(
            &self,
            _request: GenerationRequest,
        ) -> skippy_inference_api::InferenceResult<GenerationResponse> {
            Ok(GenerationResponse::new(
                "mock-model",
                "hello-unary",
                Usage::new(4, 2),
            ))
        }

        async fn chat_completion_with_context(
            &self,
            request: GenerationRequest,
            context: InferenceRequestContext,
        ) -> skippy_inference_api::InferenceResult<GenerationResponse> {
            self.calls.complete_contexts.lock().unwrap().push(context);
            self.chat_completion(request).await
        }

        async fn chat_completion_stream(
            &self,
            _request: GenerationRequest,
            context: InferenceRequestContext,
        ) -> skippy_inference_api::InferenceResult<GenerationEventStream> {
            self.calls
                .stream_contexts
                .lock()
                .unwrap()
                .push(context.clone());
            if self.hold_open_after_first {
                let first =
                    stream::once(async { Ok(GenerationEvent::delta("mock-model", "part-1")) });
                let tail = stream::once(async move {
                    context.cancellation_token().cancelled().await;
                    Ok(GenerationEvent::done("mock-model"))
                });
                return Ok(Box::pin(first.chain(tail)));
            }
            let events = vec![
                Ok(GenerationEvent::delta("mock-model", "hello ")),
                Ok(GenerationEvent::delta("mock-model", "world")),
                Ok(GenerationEvent::done("mock-model")),
                Ok(GenerationEvent::usage("mock-model", Usage::new(5, 2))),
            ];
            Ok(Box::pin(stream::iter(events)))
        }

        fn http_exchange_policy(&self) -> Option<Arc<dyn HttpExchangePolicy>> {
            self.with_exchange_policy
                .then(|| Arc::new(StubExchangePolicy) as Arc<dyn HttpExchangePolicy>)
        }
    }

    fn chat_http_request(body: &serde_json::Value) -> Vec<u8> {
        let json = body.to_string();
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            json.len(),
            json
        )
        .into_bytes()
    }

    async fn spawn_http_router(
        backend: Arc<dyn InferenceBackend>,
    ) -> (u16, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let router = skippy_inference_api::router_for(backend);
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (port, handle)
    }

    async fn make_local_test_node(
        port: u16,
        mode: LocalStreamMode,
        backend: Arc<dyn InferenceBackend>,
    ) -> mesh::Node {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Host { http_port: 9337 })
            .await
            .expect("test node");
        node.set_local_stream_mode(mode);
        node.register_native_backend("mock-model", "inst-0", port, Some(backend), None, None)
            .await;
        node
    }

    fn test_logging(
        attachment: &OpenAiLifecycleAttachment,
        request_id: RequestId,
    ) -> RouteAttemptLoggingContext<'_> {
        RouteAttemptLoggingContext {
            request_id,
            retry_policy: ResponseRetryPolicy::next_target_available(false),
            response_adapter: ResponseAdapter::None,
            responses_turn: None,
            route_observer: attachment.route_observer(),
            served_by: None,
            peer_served_model_sink: None,
            trust: RequestTrust::UNRESTRICTED,
            receipt_audit: None,
        }
    }

    #[tokio::test]
    async fn legacy_mode_uses_loopback_http_unchanged() {
        let calls = RecordedCalls::default();
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend {
            calls: calls.clone(),
            hold_open_after_first: false,
            with_exchange_policy: false,
        });
        let (port, server) = spawn_http_router(backend.clone()).await;
        let node = make_local_test_node(port, LocalStreamMode::Legacy, backend).await;

        let req = chat_http_request(&serde_json::json!({
            "model": "mock-model",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        }));
        let (mut client_writer, mut client_reader) = ClientStream::capture_pair(64 * 1024);
        let attachment = OpenAiLifecycleAttachment::unowned();
        let request_id = RequestId::new();
        let result = super::super::routing::route_local_attempt(
            &node,
            &mut client_writer,
            port,
            Some("mock-model"),
            &req,
            test_logging(&attachment, request_id),
        )
        .await;
        drop(client_writer);

        let mut wire = Vec::new();
        client_reader.read_to_end(&mut wire).await.unwrap();
        let text = String::from_utf8(wire).unwrap();

        assert!(matches!(
            result,
            RouteAttemptResult::Delivered {
                status_code: 200,
                ..
            }
        ));
        assert!(text.contains("HTTP/1.1 200 OK"));
        assert!(text.contains("data: [DONE]\n\n"));
        assert_eq!(calls.stream_contexts.lock().unwrap().len(), 1);
        server.abort();
        node.endpoint.close().await;
    }

    #[tokio::test]
    async fn experimental_streaming_bypasses_loopback_tcp_for_chat_stream() {
        let unused_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = unused_listener.local_addr().unwrap().port();
        let calls = RecordedCalls::default();
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend {
            calls: calls.clone(),
            hold_open_after_first: false,
            with_exchange_policy: false,
        });
        let node =
            make_local_test_node(port, LocalStreamMode::ExperimentalStreaming, backend).await;

        let req = chat_http_request(&serde_json::json!({
            "model": "mock-model",
            "stream": true,
            "stream_options": {"include_usage": true},
            "messages": [{"role": "user", "content": "hi"}]
        }));
        let (mut client_writer, mut client_reader) = ClientStream::capture_pair(64 * 1024);
        let attachment = OpenAiLifecycleAttachment::unowned();
        let request_id = RequestId::new();
        let result = super::super::routing::route_local_attempt(
            &node,
            &mut client_writer,
            port,
            Some("mock-model"),
            &req,
            test_logging(&attachment, request_id),
        )
        .await;
        drop(client_writer);

        tokio::select! {
            biased;
            accepted = unused_listener.accept() => {
                panic!("loopback listener unexpectedly dialed: {accepted:?}");
            }
            _ = tokio::task::yield_now() => {}
        }

        let mut wire = Vec::new();
        client_reader.read_to_end(&mut wire).await.unwrap();
        let text = String::from_utf8(wire).unwrap();
        assert!(matches!(
            result,
            RouteAttemptResult::Delivered {
                status_code: 200,
                ..
            }
        ));
        assert!(text.contains("text/event-stream"));
        assert!(text.contains("Connection: close\r\n"));
        assert!(!text.contains("Connection: keep-alive"));
        assert!(text.contains("hello "));
        assert!(text.contains("world"));
        assert!(text.contains("data: [DONE]\n\n"));
        node.endpoint.close().await;
    }

    #[tokio::test]
    async fn experimental_streaming_bypasses_loopback_tcp_for_non_streaming_chat() {
        let unused_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = unused_listener.local_addr().unwrap().port();
        let calls = RecordedCalls::default();
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend {
            calls: calls.clone(),
            hold_open_after_first: false,
            with_exchange_policy: false,
        });
        let node =
            make_local_test_node(port, LocalStreamMode::ExperimentalStreaming, backend).await;

        let req = chat_http_request(&serde_json::json!({
            "model": "mock-model",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}]
        }));
        let (mut client_writer, mut client_reader) = ClientStream::capture_pair(64 * 1024);
        let attachment = OpenAiLifecycleAttachment::unowned();
        let request_id = RequestId::new();
        let result = super::super::routing::route_local_attempt(
            &node,
            &mut client_writer,
            port,
            Some("mock-model"),
            &req,
            test_logging(&attachment, request_id),
        )
        .await;
        drop(client_writer);

        tokio::select! {
            biased;
            accepted = unused_listener.accept() => {
                panic!("loopback listener unexpectedly dialed: {accepted:?}");
            }
            _ = tokio::task::yield_now() => {}
        }

        let mut wire = Vec::new();
        client_reader.read_to_end(&mut wire).await.unwrap();
        let text = String::from_utf8(wire).unwrap();
        assert!(matches!(
            result,
            RouteAttemptResult::Delivered {
                status_code: 200,
                ..
            }
        ));
        assert!(text.contains("application/json"));
        assert!(text.contains("hello-unary"));
        assert_eq!(calls.complete_contexts.lock().unwrap().len(), 1);
        node.endpoint.close().await;
    }

    #[tokio::test]
    async fn experimental_streaming_cancels_backend_on_client_disconnect() {
        let calls = RecordedCalls::default();
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend {
            calls: calls.clone(),
            hold_open_after_first: true,
            with_exchange_policy: false,
        });
        let node =
            make_local_test_node(19001, LocalStreamMode::ExperimentalStreaming, backend).await;

        let req = chat_http_request(&serde_json::json!({
            "model": "mock-model",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        }));
        let (mut client_writer, mut client_reader) = ClientStream::capture_pair(64 * 1024);
        let attachment = OpenAiLifecycleAttachment::unowned();
        let request_id = RequestId::new();

        let route_task = {
            let node = node.clone();
            tokio::spawn(async move {
                super::super::routing::route_local_attempt(
                    &node,
                    &mut client_writer,
                    19001,
                    Some("mock-model"),
                    &req,
                    test_logging(&attachment, request_id),
                )
                .await
            })
        };

        let mut head_buf = [0u8; 512];
        let _ = client_reader.read(&mut head_buf).await.unwrap();
        drop(client_reader);

        let result = route_task.await.unwrap();
        assert_eq!(result, RouteAttemptResult::ClientDisconnected);
        {
            let captured = calls.stream_contexts.lock().unwrap();
            assert_eq!(captured.len(), 1);
            assert!(captured[0].cancellation_token().is_cancelled());
        }
        node.endpoint.close().await;
    }

    #[tokio::test]
    async fn experimental_streaming_preserves_request_class_and_request_id() {
        let calls = RecordedCalls::default();
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend {
            calls: calls.clone(),
            hold_open_after_first: false,
            with_exchange_policy: false,
        });
        let node =
            make_local_test_node(19002, LocalStreamMode::ExperimentalStreaming, backend).await;
        let peer_id = node.id();

        let req = chat_http_request(&serde_json::json!({
            "model": "mock-model",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}]
        }));
        let (mut client_writer, mut client_reader) = ClientStream::capture_pair(64 * 1024);
        let attachment = OpenAiLifecycleAttachment::unowned();
        let request_id = RequestId::new();
        let expected_id = skippy_inference_api::RequestId::from(request_id.as_uuid());

        let scope = mesh::PrivateScope::new(hex::encode(peer_id.as_bytes()));
        let result = mesh::with_private_scope(
            Some(scope),
            mesh::request_tier::with_request_tier(
                mesh::request_tier::InferenceRequestTier::Trusted,
                async {
                    super::super::routing::route_local_attempt(
                        &node,
                        &mut client_writer,
                        19002,
                        Some("mock-model"),
                        &req,
                        test_logging(&attachment, request_id),
                    )
                    .await
                },
            ),
        )
        .await;
        drop(client_writer);
        let mut wire = Vec::new();
        client_reader.read_to_end(&mut wire).await.unwrap();

        assert!(matches!(
            result,
            RouteAttemptResult::Delivered {
                status_code: 200,
                ..
            }
        ));
        {
            let captured = calls.complete_contexts.lock().unwrap();
            assert_eq!(captured.len(), 1);
            assert_eq!(captured[0].request_id(), Some(expected_id));
            assert_eq!(
                captured[0].request_class(),
                InferenceRequestClass::new(InferenceRequestTier::Trusted, true)
            );
        }
        node.endpoint.close().await;
    }

    #[tokio::test]
    async fn experimental_streaming_falls_back_cleanly_for_unhandled_paths() {
        let calls = RecordedCalls::default();
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend {
            calls: calls.clone(),
            hold_open_after_first: false,
            with_exchange_policy: false,
        });
        let (port, server) = spawn_http_router(backend.clone()).await;
        let node =
            make_local_test_node(port, LocalStreamMode::ExperimentalStreaming, backend).await;

        let models_req = b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        let (mut client_writer, mut client_reader) = ClientStream::capture_pair(64 * 1024);
        let attachment = OpenAiLifecycleAttachment::unowned();
        let request_id = RequestId::new();
        let result = super::super::routing::route_local_attempt(
            &node,
            &mut client_writer,
            port,
            Some("mock-model"),
            models_req,
            test_logging(&attachment, request_id),
        )
        .await;
        drop(client_writer);

        let mut wire = Vec::new();
        client_reader.read_to_end(&mut wire).await.unwrap();
        let text = String::from_utf8(wire).unwrap();

        assert!(matches!(
            result,
            RouteAttemptResult::Delivered {
                status_code: 200,
                ..
            }
        ));
        assert!(text.contains("mock-model"));
        assert!(calls.stream_contexts.lock().unwrap().is_empty());
        assert!(calls.complete_contexts.lock().unwrap().is_empty());
        server.abort();
        node.endpoint.close().await;
    }

    #[tokio::test]
    async fn experimental_streaming_observes_usage_and_echoes_capsule_nonces() {
        let calls = RecordedCalls::default();
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend {
            calls: calls.clone(),
            hold_open_after_first: false,
            with_exchange_policy: false,
        });
        let node =
            make_local_test_node(19003, LocalStreamMode::ExperimentalStreaming, backend).await;

        let json = serde_json::json!({
            "model": "mock-model",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\nx-capsule-client-nonce: nonce-123\r\nx-capsule-nonce-origin: frontend\r\n\r\n{}",
            json.len(),
            json
        )
        .into_bytes();

        let (mut client_writer, mut client_reader) = ClientStream::capture_pair(64 * 1024);
        let attachment = OpenAiLifecycleAttachment::unowned();
        let request_id = RequestId::new();
        let result = super::super::routing::route_local_attempt(
            &node,
            &mut client_writer,
            19003,
            Some("mock-model"),
            &req,
            test_logging(&attachment, request_id),
        )
        .await;
        drop(client_writer);

        let mut wire = Vec::new();
        client_reader.read_to_end(&mut wire).await.unwrap();
        let text = String::from_utf8(wire).unwrap();

        match result {
            RouteAttemptResult::Delivered {
                status_code: 200,
                usage: Some(usage),
                ..
            } => {
                assert_eq!(usage.prompt_tokens, Some(5));
                assert_eq!(usage.completion_tokens, Some(2));
            }
            other => panic!("expected Delivered with observed usage, got {other:?}"),
        }
        assert!(text.contains("Connection: close\r\n"));
        assert!(text.contains("x-capsule-client-nonce: nonce-123\r\n"));
        assert!(text.contains("x-capsule-nonce-origin: frontend\r\n"));
        assert!(!text.contains("\"prompt_tokens\":5"));
        assert!(
            calls.stream_contexts.lock().unwrap()[0].observes_stream_usage(),
            "streaming context must request usage observation"
        );
        node.endpoint.close().await;
    }

    #[tokio::test]
    async fn experimental_streaming_falls_back_when_exchange_policy_is_active() {
        let calls = RecordedCalls::default();
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend {
            calls: calls.clone(),
            hold_open_after_first: false,
            with_exchange_policy: true,
        });
        let (port, server) = spawn_http_router(backend.clone()).await;
        let node =
            make_local_test_node(port, LocalStreamMode::ExperimentalStreaming, backend).await;

        let req = chat_http_request(&serde_json::json!({
            "model": "mock-model",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}]
        }));
        let (mut client_writer, mut client_reader) = ClientStream::capture_pair(64 * 1024);
        let attachment = OpenAiLifecycleAttachment::unowned();
        let request_id = RequestId::new();
        let result = super::super::routing::route_local_attempt(
            &node,
            &mut client_writer,
            port,
            Some("mock-model"),
            &req,
            test_logging(&attachment, request_id),
        )
        .await;
        drop(client_writer);

        let mut wire = Vec::new();
        client_reader.read_to_end(&mut wire).await.unwrap();
        let text = String::from_utf8(wire).unwrap();

        assert!(matches!(
            result,
            RouteAttemptResult::Delivered {
                status_code: 200,
                ..
            }
        ));
        assert!(text.contains("hello-unary"));
        server.abort();
        node.endpoint.close().await;
    }

    #[test]
    fn parse_rejects_bad_content_type_and_duplicate_content_length() {
        let bad_ct = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}";
        assert!(parse_eligible_chat_request(bad_ct).is_none());

        let json = serde_json::json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let dup_cl = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nContent-Length: {}\r\n\r\n{}",
            json.len(),
            json.len(),
            json
        );
        assert!(parse_eligible_chat_request(dup_cl.as_bytes()).is_none());
    }
}
