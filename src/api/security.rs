//! Local API security guard refusing cross-site browser requests and DNS-rebinding Host headers.

use axum::http::HeaderMap;

use crate::config::ServerConfig;

/// Validates `Host` and optional `Origin` headers against loopback + configured allowlists.
pub fn validate_local_request(headers: &HeaderMap, cfg: &ServerConfig) -> Result<(), &'static str> {
    if let Some(host_val) = headers.get("host").and_then(|v| v.to_str().ok()) {
        let host = host_val
            .split(':')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_loopback = matches!(host.as_str(), "127.0.0.1" | "localhost" | "[::1]" | "::1");
        let allowed = cfg
            .allowed_hosts
            .iter()
            .any(|h| h.eq_ignore_ascii_case(&host));
        if !is_loopback && !allowed {
            return Err("forbidden Host header (DNS-rebinding protection)");
        }
    }

    if let Some(origin_val) = headers.get("origin").and_then(|v| v.to_str().ok()) {
        let lower = origin_val.trim().to_ascii_lowercase();
        let is_loopback_origin = lower.starts_with("http://127.0.0.1")
            || lower.starts_with("https://127.0.0.1")
            || lower.starts_with("http://localhost")
            || lower.starts_with("https://localhost")
            || lower.starts_with("http://[::1]");
        let allowed = cfg
            .allowed_origins
            .iter()
            .any(|o| o.trim().eq_ignore_ascii_case(&lower));
        if !is_loopback_origin && !allowed {
            return Err("forbidden cross-site Origin header");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn rejects_dns_rebinding_and_cross_site_origins() {
        let cfg = ServerConfig::default();

        let mut ok_headers = HeaderMap::new();
        ok_headers.insert("host", HeaderValue::from_static("127.0.0.1:8790"));
        assert!(validate_local_request(&ok_headers, &cfg).is_ok());

        let mut evil_host = HeaderMap::new();
        evil_host.insert("host", HeaderValue::from_static("evil.rebind.test:8790"));
        assert!(validate_local_request(&evil_host, &cfg).is_err());

        let mut evil_origin = HeaderMap::new();
        evil_origin.insert("host", HeaderValue::from_static("127.0.0.1:8790"));
        evil_origin.insert(
            "origin",
            HeaderValue::from_static("https://attacker.example"),
        );
        assert!(validate_local_request(&evil_origin, &cfg).is_err());
    }
}
