use super::common::{ResponseRetryPolicy, RouteAttemptLoggingContext, RouteAttemptResult};
use crate::logging::OpenAiLifecycleAttachment;
use crate::mesh::{self, NodeStartupSpec, ScopedNodeIdentity};
use crate::network::openai::client_stream::ClientStream;
use crate::network::openai::request_normalize::ResponseAdapter;
use crate::network::request_trust::RequestTrust;
use async_trait::async_trait;
use futures_util::stream;
use mesh_llm_events::logging::identifiers::RequestId;
use skippy_inference_api::generation::{
    GenerationEvent, GenerationEventStream, GenerationResponse,
};
use skippy_inference_api::{InferenceBackend, LocalStreamMode, ModelObject, Usage};
use std::net::Ipv4Addr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::AsyncReadExt;
use tokio::net::TcpListener;

pub struct LocalStreamBenchSample {
    pub ttft_us: Option<u64>,
    pub inter_chunk_us: Vec<u64>,
    pub total_us: u64,
    pub chunk_count: u64,
}

struct BenchBackend {
    chunks: usize,
    chunk_delay: Duration,
}

#[async_trait]
impl InferenceBackend for BenchBackend {
    async fn models(&self) -> skippy_inference_api::InferenceResult<Vec<ModelObject>> {
        Ok(vec![ModelObject::new("bench-model")])
    }

    async fn chat_completion(
        &self,
        _request: GenerationRequest,
    ) -> skippy_inference_api::InferenceResult<GenerationResponse> {
        Ok(GenerationResponse::new(
            "bench-model",
            "bench-unary",
            Usage::new(16, self.chunks as u32),
        ))
    }

    async fn chat_completion_stream(
        &self,
        _request: GenerationRequest,
        context: skippy_inference_api::InferenceRequestContext,
    ) -> skippy_inference_api::InferenceResult<GenerationEventStream> {
        let total = self.chunks;
        let delay = self.chunk_delay;
        let stream = stream::unfold(0usize, move |idx| {
            let context = context.clone();
            async move {
                if context.is_cancelled() || idx > total + 1 {
                    return None;
                }
                if idx < total {
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    Some((Ok(GenerationEvent::delta("bench-model", "tok ")), idx + 1))
                } else if idx == total {
                    Some((Ok(GenerationEvent::done("bench-model")), idx + 1))
                } else {
                    Some((
                        Ok(GenerationEvent::usage(
                            "bench-model",
                            Usage::new(16, total as u32),
                        )),
                        idx + 1,
                    ))
                }
            }
        });
        Ok(Box::pin(stream))
    }
}

use skippy_inference_api::generation::GenerationRequest;

pub struct LocalStreamBenchHarness {
    node: mesh::Node,
    port: u16,
    server: Option<tokio::task::JoinHandle<()>>,
    _reserved_listener: Option<TcpListener>,
    _state_dir: tempfile::TempDir,
}

impl LocalStreamBenchHarness {
    pub async fn new(experimental: bool, chunks: usize, delay: Duration) -> Self {
        let backend: Arc<dyn InferenceBackend> = Arc::new(BenchBackend {
            chunks,
            chunk_delay: delay,
        });

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind bench");
        let port = listener.local_addr().expect("bench addr").port();
        let (server, _reserved_listener) = if experimental {
            (None, Some(listener))
        } else {
            let router = skippy_inference_api::router_for(backend.clone());
            let handle = tokio::spawn(async move {
                let _ = axum::serve(listener, router).await;
            });
            (Some(handle), None)
        };

        let state_dir = tempfile::TempDir::new().expect("bench state dir");
        let (node, _channels) = mesh::Node::start_with_spec(NodeStartupSpec {
            role: mesh::NodeRole::Host {
                http_port: if experimental { 9338 } else { 9337 },
            },
            relay: mesh::RelayConfig {
                urls: &[],
                auths: &Default::default(),
                policy: mesh::RelayPolicy::Disabled,
            },
            quic_bind: mesh::QuicBindSelection {
                ip: Some(Ipv4Addr::LOCALHOST.into()),
                port: None,
            },
            max_vram_gb: Some(0.0),
            enumerate_host: false,
            owner_config: None,
            config_path: None,
            memory_config_state: Some(Box::default()),
            local_mesh_requirements: crate::MeshRequirements::unrestricted(),
            identity: Some(ScopedNodeIdentity {
                key: iroh::SecretKey::generate(),
                state_dir: state_dir.path().to_path_buf(),
            }),
        })
        .await
        .expect("start bench node");

        node.set_local_stream_mode(if experimental {
            LocalStreamMode::ExperimentalStreaming
        } else {
            LocalStreamMode::Legacy
        });
        node.register_native_backend("bench-model", "inst-bench", port, Some(backend), None, None)
            .await;

        Self {
            node,
            port,
            server,
            _reserved_listener,
            _state_dir: state_dir,
        }
    }

    pub fn make_chat_request(&self) -> Vec<u8> {
        let body = serde_json::json!({
            "model": "bench-model",
            "stream": true,
            "messages": [{"role": "user", "content": "benchmark"}]
        })
        .to_string();
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        )
        .into_bytes()
    }

    pub async fn run_round(
        &self,
        raw_request: &[u8],
        concurrency: usize,
    ) -> (Vec<LocalStreamBenchSample>, f64) {
        let round_start = Instant::now();
        let mut handles = Vec::with_capacity(concurrency);
        for _ in 0..concurrency {
            let node = self.node.clone();
            let port = self.port;
            let req = raw_request.to_vec();
            handles.push(tokio::spawn(async move {
                run_one_request(&node, port, &req).await
            }));
        }
        let mut samples = Vec::with_capacity(concurrency);
        for handle in handles {
            samples.push(handle.await.expect("benchmark worker joined"));
        }
        (samples, round_start.elapsed().as_secs_f64())
    }

    pub async fn shutdown(self) {
        if let Some(server) = self.server {
            server.abort();
        }
        self.node.close_endpoint().await;
    }
}

async fn run_one_request(
    node: &mesh::Node,
    port: u16,
    raw_request: &[u8],
) -> LocalStreamBenchSample {
    let (mut client_writer, mut client_reader) = ClientStream::capture_pair(256 * 1024);
    let request_id = RequestId::new();
    let start = Instant::now();

    let server_node = node.clone();
    let req_bytes = raw_request.to_vec();
    let server_task = tokio::spawn(async move {
        let attachment = OpenAiLifecycleAttachment::unowned();
        let logging = RouteAttemptLoggingContext {
            request_id,
            retry_policy: ResponseRetryPolicy::next_target_available(false),
            response_adapter: ResponseAdapter::None,
            responses_turn: None,
            route_observer: attachment.route_observer(),
            served_by: None,
            peer_served_model_sink: None,
            trust: RequestTrust::UNRESTRICTED,
            receipt_audit: None,
        };
        let result = super::routing::route_local_attempt(
            &server_node,
            &mut client_writer,
            port,
            Some("bench-model"),
            &req_bytes,
            logging,
        )
        .await;
        assert!(
            matches!(
                result,
                RouteAttemptResult::Delivered {
                    status_code: 200,
                    ..
                }
            ),
            "unexpected benchmark route result: {result:?}"
        );
    });

    let sample = read_sse_sample(&mut client_reader, start).await;
    server_task.await.expect("route task joined");
    sample
}

fn is_content_delta_frame(data_payload: &str) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(data_payload) else {
        return false;
    };
    let Some(choices) = value.get("choices").and_then(|c| c.as_array()) else {
        return false;
    };
    choices.iter().any(|choice| {
        let Some(delta) = choice.get("delta") else {
            return false;
        };
        delta
            .get("content")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty())
            || delta
                .get("reasoning_content")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.is_empty())
            || delta
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .is_some_and(|arr| !arr.is_empty())
    })
}

async fn read_sse_sample<R: AsyncReadExt + Unpin>(
    reader: &mut R,
    start: Instant,
) -> LocalStreamBenchSample {
    let mut read_buf = [0u8; 8192];
    let mut pending = Vec::with_capacity(16 * 1024);
    let mut header_skipped = false;
    let mut ttft_us = None;
    let mut prev_chunk_at: Option<Instant> = None;
    let mut inter_chunk_us = Vec::new();
    let mut chunk_count = 0u64;

    loop {
        let n = reader.read(&mut read_buf).await.expect("read sse bytes");
        if n == 0 {
            break;
        }
        pending.extend_from_slice(&read_buf[..n]);
        if !header_skipped {
            if let Some(end) = pending.windows(4).position(|w| w == b"\r\n\r\n") {
                pending.drain(..end + 4);
                header_skipped = true;
            } else {
                continue;
            }
        }
        while let Some(frame_end) = pending.windows(2).position(|w| w == b"\n\n") {
            let now = Instant::now();
            let frame_bytes = pending[..frame_end].to_vec();
            pending.drain(..frame_end + 2);
            let frame = String::from_utf8_lossy(&frame_bytes);
            if frame.lines().any(|line| line.trim() == "data: [DONE]") {
                continue;
            }
            for line in frame.lines() {
                if let Some(payload) = line.trim_start().strip_prefix("data:") {
                    let payload = payload.trim_start();
                    if payload == "[DONE]" || !is_content_delta_frame(payload) {
                        continue;
                    }
                    let elapsed = now.duration_since(start).as_micros() as u64;
                    if ttft_us.is_none() {
                        ttft_us = Some(elapsed);
                    }
                    if let Some(prev) = prev_chunk_at {
                        inter_chunk_us.push(now.duration_since(prev).as_micros() as u64);
                    }
                    prev_chunk_at = Some(now);
                    chunk_count += 1;
                }
            }
        }
    }

    LocalStreamBenchSample {
        ttft_us,
        inter_chunk_us,
        total_us: start.elapsed().as_micros() as u64,
        chunk_count,
    }
}
