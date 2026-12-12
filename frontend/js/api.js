/**
 * Centralized HTTP client for MLForge backend requests.
 * Automatically picks local FastAPI during localhost development and the
 * Render deployment URL when hosted remotely, handles 401 session expiry,
 * and formats FastAPI/Pydantic validation errors cleanly.
 */

const PRODUCTION_API_URL = "https://ml-forge.onrender.com";

function resolveApiBase() {
    if (window.MLFORGE_API_BASE) {
        return window.MLFORGE_API_BASE;
    }
    const override = localStorage.getItem("mlforge_api_base");
    if (override) {
        return override;
    }
    if (window.location.pathname.startsWith("/app") && window.location.protocol.startsWith("http")) {
        return "";
    }
    const host = window.location.hostname;
    if (host === "localhost" || host === "127.0.0.1" || window.location.protocol === "file:") {
        return "http://127.0.0.1:8000";
    }
    return PRODUCTION_API_URL;
}

const API_BASE = resolveApiBase();

function warmUpApi() {
    // Ping health check quietly while user fills out login/signup to wake Render free tier.
    fetch(`${API_BASE}/`, { method: "GET" }).catch(() => {});
}

function extractApiError(payload, statusCode) {
    if (payload && typeof payload.detail === "string") {
        return payload.detail;
    }
    if (payload && Array.isArray(payload.detail)) {
        return payload.detail
            .map((item) => {
                const field = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : "input";
                return `${field}: ${item.msg}`;
            })
            .join(" | ");
    }
    if (statusCode >= 500) {
        return "Server error while processing the request. Please try again shortly.";
    }
    return `Request failed with status ${statusCode}`;
}

async function _sendFetch(endpoint, options, useAuth) {
    const headers = new Headers(options.headers || {});
    if (useAuth) {
        const token = localStorage.getItem("token");
        if (token) {
            headers.set("Authorization", `Bearer ${token}`);
        }
    }

    let response;
    const maxAttempts = useAuth ? 1 : 2;
    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
        try {
            response = await fetch(`${API_BASE}${endpoint}`, { ...options, headers });
        } catch (_networkErr) {
            if (attempt < maxAttempts) {
                await new Promise((resolve) => setTimeout(resolve, 4000));
                continue;
            }
            throw new Error(`Unable to reach API server (${API_BASE || window.location.origin}). Wait a moment if the server is waking up and retry.`);
        }
        if ((response.status === 502 || response.status === 503 || response.status === 504) && attempt < maxAttempts) {
            await new Promise((resolve) => setTimeout(resolve, 4000));
            continue;
        }
        break;
    }

    if (response.status === 401 && useAuth) {
        localStorage.removeItem("token");
        window.location.href = "index.html?expired=1";
        throw new Error("Session expired. Redirecting to sign in.");
    }

    const rawText = await response.text();
    let data = null;
    if (rawText) {
        try {
            data = JSON.parse(rawText);
        } catch (_parseErr) {
            data = null;
        }
    }

    if (!response.ok) {
        throw new Error(extractApiError(data, response.status));
    }

    return data;
}

async function apiRequest(endpoint, method = "GET", body = null, useAuth = false) {
    const options = {
        method,
        headers: { "Content-Type": "application/json" },
    };
    if (body !== null) {
        options.body = JSON.stringify(body);
    }
    return _sendFetch(endpoint, options, useAuth);
}

async function apiUpload(endpoint, formData) {
    return _sendFetch(endpoint, { method: "POST", body: formData }, true);
}
