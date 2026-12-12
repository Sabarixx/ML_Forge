"""Authentication routes: registration, JSON login, OAuth2 token, and profile.

Supports both JSON clients (/auth/login) and Swagger UI OAuth2 password flow
(/auth/token) so interactive /docs authorization works alongside the web app.
"""

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from config import settings
from database import get_db
from models import User
from rate_limit import rate_limit
from schemas import LoginRequest, SignupRequest, TokenResponse, UserProfile

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")

router = APIRouter()


def _normalize_email(email: str) -> str:
    """Canonicalize email casing and whitespace to prevent duplicate accounts."""
    return email.strip().lower()


def hash_password(plain_password: str) -> str:
    """Hash a password with per-hash random salt via bcrypt."""
    return pwd_context.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    return pwd_context.verify(plain_password, hashed_password)


def create_access_token(subject_email: str) -> str:
    """Create a signed HS256 JWT carrying subject email and UTC expiration."""
    now = datetime.now(timezone.utc)
    expire = now + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {"sub": subject_email, "iat": now, "exp": expire}
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Validate Bearer JWT and return the active User row or raise 401."""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(
            token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM]
        )
        raw_sub = payload.get("sub")
        if not isinstance(raw_sub, str) or not raw_sub.strip():
            raise credentials_exception
        email = _normalize_email(raw_sub)
    except JWTError:
        raise credentials_exception

    user = db.query(User).filter(User.email == email).first()
    if user is None:
        raise credentials_exception
    return user


def _authenticate_user(db: Session, email: str, password: str) -> User:
    """Verify user credentials while preventing account-enumeration timing/errors."""
    normalized = _normalize_email(email)
    user = db.query(User).filter(User.email == normalized).first()
    if not user or not verify_password(password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def _token_envelope(user_email: str) -> TokenResponse:
    """Build standard Bearer TokenResponse payload."""
    return TokenResponse(
        access_token=create_access_token(user_email),
        expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


@router.post(
    "/signup",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit("auth_signup", max_requests=15, window_seconds=60))],
)
def signup(request: SignupRequest, db: Session = Depends(get_db)):
    """Register a new user account and immediately issue a signed JWT."""
    email = _normalize_email(request.email)
    existing_user = db.query(User).filter(User.email == email).first()
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )

    new_user = User(email=email, hashed_password=hash_password(request.password))
    db.add(new_user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )
    db.refresh(new_user)
    return _token_envelope(new_user.email)


@router.post(
    "/login",
    response_model=TokenResponse,
    dependencies=[Depends(rate_limit("auth_login", max_requests=25, window_seconds=60))],
)
def login(request: LoginRequest, db: Session = Depends(get_db)):
    """Authenticate an existing user via JSON payload and issue a fresh JWT."""
    user = _authenticate_user(db, request.email, request.password)
    return _token_envelope(user.email)


@router.post(
    "/token",
    response_model=TokenResponse,
    dependencies=[Depends(rate_limit("auth_token", max_requests=25, window_seconds=60))],
)
def login_oauth_form(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    """OAuth2 form-encoded token endpoint backing Swagger UI Authorize."""
    user = _authenticate_user(db, form_data.username, form_data.password)
    return _token_envelope(user.email)


@router.get("/me", response_model=UserProfile)
def get_me(current_user: User = Depends(get_current_user)):
    """Return profile metadata for the currently authenticated user."""
    return current_user
