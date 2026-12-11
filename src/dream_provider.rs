use crate::dream::{DreamProvider, Suggestion};
use anyhow::{bail, ensure, Context};
use reqwest::{redirect::Policy, Client, Url};
use serde::Serialize;
use std::future::Future;
use std::time::Duration;

const REQUEST_LIMIT: usize = 96 * 1024;
const RESPONSE_LIMIT: usize = crate::dream::MAX_SUGGESTION_BYTES;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const CONNECT_RETRY_DELAY: Duration = Duration::from_millis(250);

pub struct LocalProvider {
    endpoint: Url,
    client: Client,
    budget: ProposalBudget,
}

#[derive(Clone, Copy, Debug, Default, Serialize, clap::Args)]
pub struct ProposalBudget {
    /// Maximum provider-reported input plus output tokens per proposal
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u64>,
    /// Maximum provider-reported cost in millionths of a US dollar per proposal
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    max_cost_microusd: Option<u64>,
}

#[derive(Serialize)]
struct ProposalRequest<'a> {
    version: u8,
    untrusted_evidence: &'a str,
    #[serde(flatten)]
    budget: ProposalBudget,
}

impl LocalProvider {
    pub fn new(endpoint: &str, budget: ProposalBudget) -> anyhow::Result<Self> {
        let endpoint = Url::parse(endpoint).context("invalid local provider endpoint")?;
        if endpoint.scheme() != "http"
            || !endpoint.username().is_empty()
            || endpoint.password().is_some()
            || endpoint.query().is_some()
            || endpoint.fragment().is_some()
        {
            bail!("provider endpoint must be an HTTP loopback URL without credentials or query");
        }
        let host = endpoint
            .host_str()
            .context("provider endpoint must have a loopback IP literal host")?;
        let ip: std::net::IpAddr = host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse()
            .context("provider endpoint must have a loopback IP literal host")?;
        if !ip.is_loopback() {
            bail!("provider endpoint must use a loopback IP literal");
        }

        let client = Client::builder()
            .no_proxy()
            .redirect(Policy::none())
            .retry(reqwest::retry::never())
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(REQUEST_TIMEOUT)
            .build()
            .context("building local provider HTTP client")?;
        Ok(Self {
            endpoint,
            client,
            budget,
        })
    }
}

#[async_trait::async_trait]
impl DreamProvider for LocalProvider {
    async fn propose(&self, evidence: &str) -> anyhow::Result<Suggestion> {
        if evidence.len() > crate::dream::MAX_EVIDENCE_BYTES {
            bail!("provider evidence exceeds the configured size limit");
        }
        let body = serde_json::to_vec(&ProposalRequest {
            version: 1,
            untrusted_evidence: evidence,
            budget: self.budget,
        })?;
        if body.len() > REQUEST_LIMIT {
            bail!("provider request exceeds the configured size limit");
        }

        let send = || {
            self.client
                .post(self.endpoint.clone())
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .body(body.clone())
                .send()
        };
        let mut response = connect_retry(send, reqwest::Error::is_connect)
            .await
            .context("sending request to local provider")?;
        ensure!(
            response.status().is_success(),
            "local provider returned HTTP {}",
            response.status()
        );
        if response
            .content_length()
            .is_some_and(|length| length > RESPONSE_LIMIT as u64)
        {
            bail!("local provider response exceeds the configured size limit");
        }
        let mut bytes = Vec::with_capacity(RESPONSE_LIMIT.min(4096));
        while let Some(chunk) = response
            .chunk()
            .await
            .context("reading local provider response")?
        {
            if chunk.len() > RESPONSE_LIMIT - bytes.len() {
                bail!("local provider response exceeds the configured size limit");
            }
            bytes.extend_from_slice(&chunk);
        }
        let suggestion: Suggestion =
            serde_json::from_slice(&bytes).context("decoding local provider response")?;
        if let Some(cap) = self.budget.max_tokens {
            ensure!(
                suggestion
                    .usage
                    .as_ref()
                    .and_then(|usage| usage.input_tokens.checked_add(usage.output_tokens))
                    .is_some_and(|tokens| tokens <= cap),
                "provider token usage is missing or exceeds the configured limit"
            );
        }
        if let Some(cap) = self.budget.max_cost_microusd {
            ensure!(
                suggestion
                    .usage
                    .as_ref()
                    .and_then(|usage| usage.cost_microusd)
                    .is_some_and(|cost| cost <= cap),
                "provider cost is missing or exceeds the configured limit"
            );
        }
        Ok(suggestion)
    }
}

async fn connect_retry<T, E, F: Future<Output = Result<T, E>>>(
    mut send: impl FnMut() -> F,
    connection_failed: impl FnOnce(&E) -> bool,
) -> Result<T, E> {
    match send().await {
        // A response or a failure after connecting may already have incurred model cost.
        Err(error) if connection_failed(&error) => {
            tokio::time::sleep(CONNECT_RETRY_DELAY).await;
            send().await
        }
        result => result,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn retries_at_most_once_and_only_before_connection() {
        for (replies, expected, attempts) in [
            ([Err("connect"), Ok(42)], Ok(42), 2),
            ([Err("connect"), Err("connect")], Err("connect"), 2),
            ([Err("response"), Ok(42)], Err("response"), 1),
        ] {
            let mut calls = 0;
            let result = connect_retry(
                || {
                    let result = replies[calls];
                    calls += 1;
                    std::future::ready(result)
                },
                |error| *error == "connect",
            )
            .await;
            assert_eq!(result, expected);
            assert_eq!(calls, attempts);
        }
    }

    async fn fixture(response: Vec<u8>) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buf = [0; 4096];
            loop {
                let count = stream.read(&mut buf).await.unwrap();
                if count == 0 {
                    return;
                }
                request.extend_from_slice(&buf[..count]);
                if request.windows(4).any(|window| window == b"\r\n\r\n") {
                    break;
                }
            }
            let headers_end = request
                .windows(4)
                .position(|window| window == b"\r\n\r\n")
                .unwrap()
                + 4;
            let headers = String::from_utf8_lossy(&request[..headers_end]);
            let length = headers
                .lines()
                .find_map(|line| {
                    let (key, value) = line.split_once(':')?;
                    key.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().unwrap())
                })
                .unwrap();
            while request.len() - headers_end < length {
                let count = stream.read(&mut buf).await.unwrap();
                if count == 0 {
                    return;
                }
                request.extend_from_slice(&buf[..count]);
            }
            let headers = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                response.len()
            );
            stream.write_all(headers.as_bytes()).await.unwrap();
            stream.write_all(&response).await.unwrap();
        });
        (format!("http://{address}/propose"), server)
    }

    #[tokio::test]
    async fn decodes_a_suggestion_from_the_local_provider() {
        let (endpoint, server) = fixture(
            br#"{"content":"A concise memory","rationale":"Repeated preference"}"#.to_vec(),
        )
        .await;
        let provider = LocalProvider::new(&endpoint, ProposalBudget::default()).unwrap();
        let suggestion = provider.propose("untrusted evidence").await.unwrap();
        assert_eq!(suggestion.content, "A concise memory");
        assert_eq!(suggestion.rationale, "Repeated preference");
        server.await.unwrap();
    }

    #[tokio::test]
    async fn rejects_unreported_or_over_budget_proposals() {
        for (usage, expected) in [
            (serde_json::Value::Null, Some("token usage")),
            (
                serde_json::json!({"input_tokens": 8, "output_tokens": 3, "cost_microusd": 2}),
                Some("token usage"),
            ),
            (
                serde_json::json!({"input_tokens": u64::MAX, "output_tokens": 1, "cost_microusd": 2}),
                Some("token usage"),
            ),
            (
                serde_json::json!({"input_tokens": 8, "output_tokens": 2, "cost_microusd": null}),
                Some("provider cost"),
            ),
            (
                serde_json::json!({"input_tokens": 8, "output_tokens": 2, "cost_microusd": 3}),
                Some("provider cost"),
            ),
            (
                serde_json::json!({"input_tokens": 8, "output_tokens": 2, "cost_microusd": 2}),
                None,
            ),
        ] {
            let mut usage = usage;
            if usage.is_object() {
                usage["model"] = "fixture".into();
                usage["prompt_version"] = "v1".into();
            }
            let response =
                serde_json::json!({"content":"memory","rationale":"reason","usage":usage});
            let (endpoint, server) = fixture(serde_json::to_vec(&response).unwrap()).await;
            let budget = ProposalBudget {
                max_tokens: Some(10),
                max_cost_microusd: Some(2),
            };
            let result = LocalProvider::new(&endpoint, budget)
                .unwrap()
                .propose("evidence")
                .await;
            match expected {
                Some(message) => assert!(result.unwrap_err().to_string().contains(message)),
                None => assert_eq!(result.unwrap().content, "memory"),
            }
            server.await.unwrap();
        }
    }

    #[tokio::test]
    async fn rejects_an_oversized_response() {
        let (endpoint, server) = fixture(vec![b' '; RESPONSE_LIMIT + 1]).await;
        let provider = LocalProvider::new(&endpoint, ProposalBudget::default()).unwrap();
        let error = provider.propose("evidence").await.unwrap_err();
        assert!(error
            .to_string()
            .contains("exceeds the configured size limit"));
        server.await.unwrap();
    }

    #[test]
    fn accepts_only_loopback_ip_literals() {
        assert!(LocalProvider::new("http://[::1]:9000/propose", ProposalBudget::default()).is_ok());
        for endpoint in [
            "http://localhost/propose",
            "http://192.0.2.1/propose",
            "http://127.0.0.1/propose?token=bad",
        ] {
            assert!(
                LocalProvider::new(endpoint, ProposalBudget::default()).is_err(),
                "{endpoint}"
            );
        }
    }
}
