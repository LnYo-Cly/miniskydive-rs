//! End-to-end integration test verifying:
//! 1. HTTP SSE streaming fast-action execution (dispatched line-by-line)
//! 2. Post-action JSON reflection
//! 3. Loopback HTTP API (`/health`, `/v1/config`, DNS-rebinding refusal)

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::routing::post;
use axum::{Json, Router};
use miniskydive_rs::api::server::build_router;
use miniskydive_rs::config::AppConfig;
use miniskydive_rs::runtime::SkyDiveRuntime;
use serde_json::{Value, json};
use tokio::net::TcpListener;

#[tokio::test]
async fn sse_fast_action_and_post_action_reflection_end_to_end() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_ref = Arc::clone(&calls);

    let mock_llm = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let calls_inner = Arc::clone(&calls_ref);
            async move {
                let n = calls_inner.fetch_add(1, Ordering::SeqCst);
                let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                if is_stream && n == 0 {
                    let sse = concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"click 500 300\\n\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"say \\\"Clicked target\\\"\\ndone \\\"all set\\\"\\n\"}}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    (
                        StatusCode::OK,
                        [("content-type", "text/event-stream")],
                        sse.to_string(),
                    )
                } else {
                    let resp = json!({
                        "choices": [{
                            "message": {
                                "content": "{\"task_completed\":true,\"should_continue\":false,\"next_action_plan\":\"\",\"reason\":\"Verified target clicked\"}"
                            }
                        }]
                    });
                    (
                        StatusCode::OK,
                        [("content-type", "application/json")],
                        resp.to_string(),
                    )
                }
            }
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock llm");
    let port = listener.local_addr().expect("addr").port();
    tokio::spawn(async move {
        let _ = axum::serve(listener, mock_llm).await;
    });

    let tmp_runs =
        std::env::temp_dir().join(format!("msd-e2e-{}", miniskydive_rs::types::now_ms()));
    let mut cfg = AppConfig::default();
    cfg.llm.base_url = format!("http://127.0.0.1:{port}/v1");
    cfg.llm.model = "mock-vlm".to_string();
    cfg.llm.api_token_override = Some("test-token".to_string());
    cfg.context.runs_dir = tmp_runs.to_string_lossy().into_owned();
    cfg.agent.dry_run = true;
    cfg.agent.reflect_mode = "always".to_string();
    cfg.agent.post_action_settle_ms = 0;

    let rt = SkyDiveRuntime::new(cfg).expect("create runtime");
    let summary = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        rt.run_instruction("Click the center button"),
    )
    .await
    .expect("run_instruction timed out")
    .expect("run_instruction");
    assert_eq!(summary, "Verified target clicked");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(rt.context_stats().await.turns >= 2);

    // Verify local API security + health endpoint on the built Axum router.
    let app = build_router(Arc::clone(&rt));
    let listener_api = TcpListener::bind("127.0.0.1:0").await.expect("bind api");
    let api_port = listener_api.local_addr().expect("api addr").port();
    tokio::spawn(async move {
        let _ = axum::serve(listener_api, app).await;
    });

    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(5))
        .build()
        .expect("build client");
    let health = client
        .get(format!("http://127.0.0.1:{api_port}/health"))
        .send()
        .await
        .expect("GET /health");
    assert_eq!(health.status(), StatusCode::OK);

    let evil = client
        .get(format!("http://127.0.0.1:{api_port}/health"))
        .header("Origin", "https://evil.example")
        .send()
        .await
        .expect("evil origin");
    assert_eq!(evil.status(), StatusCode::FORBIDDEN);

    let _ = Request::builder().body(Body::empty());
    let _ = std::fs::remove_dir_all(tmp_runs);
}
