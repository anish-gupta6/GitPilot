from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


#  Auth 

class UserMeResponse(BaseModel):
    github_username: str
    display_name: Optional[str]
    avatar_url: Optional[str]
    tracked_repos: int


#  Webhook 

class WebhookResponse(BaseModel):
    status: str
    message: str


#  Repository 

class RepositoryOut(BaseModel):
    id: str
    github_repo_id: int
    name: str
    organization: str
    full_name: str
    private: bool
    description: Optional[str]
    html_url: Optional[str]
    updated_at: datetime

    model_config = {"from_attributes": True}


class RepositoriesListResponse(BaseModel):
    repositories: List[RepositoryOut]
    total: int


class RepoSyncResponse(BaseModel):
    synced: int
    webhooks_registered: int
    webhooks_already_existed: int
    events_backfilled: int = 0
    errors: List[str]


#  Summary 

class SummaryResponse(BaseModel):
    repo_full_name: str
    period_hours: int
    event_count: int
    summary_markdown: str
    generated_at: datetime


#  Chat 

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    repo_full_name: str
    question: str
    answer: str
    context_events: int
    answered_at: datetime


#  Health 

class HealthResponse(BaseModel):
    status: str
    database: str
    ollama: str
    timestamp: datetime