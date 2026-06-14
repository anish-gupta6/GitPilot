from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from beanie import Document, Indexed
from pydantic import Field
import pymongo

#  Repository Document
class RepositoryDocument(Document):
    github_repo_id: Indexed(int)
    name: str
    organization: str
    full_name: str                  
    private: bool = False
    html_url: Optional[str] = None
    description: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    class Settings:
        name = "repositories"
        indexes = [
            pymongo.IndexModel([("github_repo_id", pymongo.ASCENDING)], unique=True),
            pymongo.IndexModel([("full_name", pymongo.ASCENDING)]),
        ]

# User Document
class UserDocument(Document):
    github_username: Indexed(str, unique=True)
    github_user_id: Optional[int] = None
    github_access_token: Optional[str] = None   
    display_name: Optional[str] = None
    avatar_url: Optional[str] = None
    tracked_repo_ids: List[int] = []            
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    class Settings:
        name = "users"
        indexes = [
            pymongo.IndexModel([("github_username", pymongo.ASCENDING)], unique=True),
            pymongo.IndexModel([("github_user_id", pymongo.ASCENDING)]),
        ]

# Git Event Document
class GitEventDocument(Document):
    repo_id: Indexed(int)          
    repo_full_name: str            
    author_github: str
    event_type: str                 
    ref_identity: str              
    summary_text: str               
    raw_payload: Dict[str, Any]
    github_delivery_id: Optional[str] = None    
    created_at: Indexed(datetime) = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    class Settings:
        name = "git_events"
        indexes = [
            pymongo.IndexModel([("repo_id", pymongo.ASCENDING)]),
            pymongo.IndexModel([("created_at", pymongo.DESCENDING)]),
            pymongo.IndexModel(
                [("repo_id", pymongo.ASCENDING), ("created_at", pymongo.DESCENDING)]
            ),
            pymongo.IndexModel([("author_github", pymongo.ASCENDING)]),
            pymongo.IndexModel(
                [("github_delivery_id", pymongo.ASCENDING)],
                unique=True, sparse=True          
            ),
        ]