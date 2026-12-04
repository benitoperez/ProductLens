"""Draft a Jira ticket from a ranked issue, and (only on an explicit click) create it through the
Jira Cloud REST API v3. Credentials come from the environment (.env) and are never logged.

    JIRA_URL=https://yoursite.atlassian.net
    JIRA_EMAIL=you@example.com
    JIRA_API_TOKEN=...
    JIRA_PROJECT_KEY=KAN
    JIRA_ISSUE_TYPE=Task          (optional)
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import httpx


@dataclass
class JiraConfig:
    url: str
    email: str
    token: str
    project: str
    issue_type: str = "Task"

    @property
    def ready(self) -> bool:
        return all([self.url, self.email, self.token, self.project])


def config_from_env() -> JiraConfig:
    import src.config  # noqa: F401  (loads .env)
    return JiraConfig(url=os.getenv("JIRA_URL", "").rstrip("/"), email=os.getenv("JIRA_EMAIL", ""),
                      token=os.getenv("JIRA_API_TOKEN", ""), project=os.getenv("JIRA_PROJECT_KEY", ""),
                      issue_type=os.getenv("JIRA_ISSUE_TYPE", "Task"))


def suggested_priority(score: float) -> str:
    return "High" if score >= 60 else "Medium" if score >= 40 else "Low"


def draft_ticket(issue: dict, quotes: list[str], app_name: str, mode_name: str, n_app_reviews: int) -> dict:
    """issue: one ranked row (theme_name, score, n_reviews, negativity, rank, keywords?)."""
    name = str(issue["theme_name"]).strip()
    n, neg = int(issue["n_reviews"]), float(issue["negativity"])
    summary = f"[{app_name}] {name}"[:240]
    lines = [
        f"Customer feedback shows a recurring issue: {name}.",
        "",
        "Evidence",
        f"- {n} of {n_app_reviews} analyzed reviews mention it ({n / max(n_app_reviews, 1):.0%}).",
        f"- {neg:.0%} of those reviews are negative.",
        f"- Priority score: {float(issue['score']):.0f}/100 (rank #{int(issue['rank'])} for {app_name}).",
    ]
    if issue.get("keywords"):
        lines.append(f"- Common words: {', '.join(issue['keywords'][:6])}.")
    if quotes:
        lines += ["", "What customers said"] + [f'- "{q.strip()[:280]}"' for q in quotes[:3]]
    lines += ["", "Suggested next steps",
              "- Reproduce the problem and confirm how many users are affected in product analytics.",
              "- Talk to 3 to 5 affected users before choosing a fix.",
              "",
              f"Source: ProductLens analysis of public reviews ({mode_name})."]
    return {"summary": summary, "description": "\n".join(lines),
            "priority": suggested_priority(float(issue["score"])), "labels": ["customer-feedback", "productlens"]}


def to_adf(text: str) -> dict:
    """Plain text -> Atlassian Document Format: blank-line separated blocks; '- ' lines become bullet lists."""
    content, para, bullets = [], [], []

    def flush():
        nonlocal para, bullets
        if para:
            content.append({"type": "paragraph", "content": [{"type": "text", "text": " ".join(para)}]})
            para = []
        if bullets:
            content.append({"type": "bulletList", "content": [
                {"type": "listItem", "content": [{"type": "paragraph", "content": [{"type": "text", "text": b}]}]}
                for b in bullets]})
            bullets = []

    for line in text.splitlines():
        s = line.strip()
        if not s:
            flush()
        elif s.startswith("- "):
            if para:
                flush()
            bullets.append(s[2:])
        else:
            if bullets:
                flush()
            para.append(s)
    flush()
    return {"type": "doc", "version": 1, "content": content}


def build_fields(draft: dict, project: str = "KEY", issue_type: str = "Task") -> dict:
    """The exact `fields` object sent to POST /rest/api/3/issue."""
    fields = {"project": {"key": project}, "issuetype": {"name": issue_type},
              "summary": draft["summary"], "description": to_adf(draft["description"]),
              "labels": draft.get("labels", [])}
    if draft.get("priority"):
        fields["priority"] = {"name": draft["priority"]}
    return fields


def create_issue(draft: dict, cfg: JiraConfig, client: httpx.Client | None = None) -> dict:
    """POST /rest/api/3/issue. Retries once without priority if the project does not use that field."""
    if not cfg.ready:
        raise RuntimeError("Jira is not configured. Add JIRA_URL, JIRA_EMAIL, JIRA_API_TOKEN and JIRA_PROJECT_KEY "
                           "to .env.")
    fields = build_fields(draft, cfg.project, cfg.issue_type)
    http = client or httpx.Client(timeout=30.0)
    url = f"{cfg.url}/rest/api/3/issue"
    r = http.post(url, json={"fields": fields}, auth=(cfg.email, cfg.token))
    if r.status_code == 400 and "priority" in r.text and "priority" in fields:
        fields.pop("priority")
        r = http.post(url, json={"fields": fields}, auth=(cfg.email, cfg.token))
    if r.status_code in (401, 403):
        raise PermissionError("Jira rejected the credentials or you lack permission to create issues in "
                              f"{cfg.project}.")
    if r.status_code >= 400:
        try:
            err = r.json()
            msg = "; ".join(err.get("errorMessages", []) + [f"{k}: {v}" for k, v in err.get("errors", {}).items()])
        except Exception:
            msg = r.text[:300]
        raise RuntimeError(f"Jira returned {r.status_code}: {msg}")
    key = r.json()["key"]
    return {"key": key, "url": f"{cfg.url}/browse/{key}"}


def check_connection(cfg: JiraConfig, client: httpx.Client | None = None) -> str:
    """Returns the project name if the credentials can see the project."""
    http = client or httpx.Client(timeout=20.0)
    r = http.get(f"{cfg.url}/rest/api/3/project/{cfg.project}", auth=(cfg.email, cfg.token))
    if r.status_code >= 400:
        raise RuntimeError(f"Jira returned {r.status_code} for project {cfg.project}.")
    return r.json().get("name", cfg.project)
