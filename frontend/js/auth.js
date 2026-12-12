/**
 * Login and registration handlers with client-side validation,
 * password visibility toggles, and expired-session feedback.
 */

(function initAuthPages() {
    if (typeof warmUpApi === "function") {
        warmUpApi();
    }
    const params = new URLSearchParams(window.location.search);
    const sessionBanner = document.getElementById("sessionBanner");
    if (sessionBanner && params.get("expired") === "1") {
        sessionBanner.textContent = "Your session expired. Sign in again to continue.";
        sessionBanner.hidden = false;
    } else if (localStorage.getItem("token")) {
        // Silently resume session if stored JWT is still valid.
        apiRequest("/auth/me", "GET", null, true)
            .then(() => {
                window.location.href = "dashboard.html";
            })
            .catch(() => {
                localStorage.removeItem("token");
            });
    }

    document.querySelectorAll(".toggle-password").forEach((btn) => {
        btn.addEventListener("click", () => {
            const target = document.getElementById(btn.dataset.target);
            if (!target) return;
            const reveal = target.type === "password";
            target.type = reveal ? "text" : "password";
            btn.textContent = reveal ? "Hide" : "Show";
            btn.setAttribute("aria-label", reveal ? "Hide password" : "Show password");
        });
    });

    const loginForm = document.getElementById("loginForm");
    if (loginForm) {
        loginForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const email = document.getElementById("email").value.trim();
            const password = document.getElementById("password").value;
            const errorMsg = document.getElementById("errorMsg");
            const submitBtn = document.getElementById("loginSubmitBtn");

            errorMsg.textContent = "";
            if (!email || !password) {
                errorMsg.textContent = "Enter both your email address and password.";
                return;
            }

            submitBtn.disabled = true;
            submitBtn.textContent = "Signing in...";
            try {
                const data = await apiRequest("/auth/login", "POST", { email, password });
                localStorage.setItem("token", data.access_token);
                window.location.href = "dashboard.html";
            } catch (err) {
                errorMsg.textContent = err.message;
                submitBtn.disabled = false;
                submitBtn.textContent = "Sign in";
            }
        });
    }

    const signupForm = document.getElementById("signupForm");
    if (signupForm) {
        signupForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const email = document.getElementById("email").value.trim();
            const password = document.getElementById("password").value;
            const confirmPassword = document.getElementById("confirmPassword").value;
            const errorMsg = document.getElementById("errorMsg");
            const submitBtn = document.getElementById("signupSubmitBtn");

            errorMsg.textContent = "";
            if (!email || !email.includes("@")) {
                errorMsg.textContent = "Enter a valid email address.";
                return;
            }
            if (password.length < 8 || password.length > 72) {
                errorMsg.textContent = "Password must be between 8 and 72 characters.";
                return;
            }
            if (password !== confirmPassword) {
                errorMsg.textContent = "Passwords do not match.";
                return;
            }

            submitBtn.disabled = true;
            submitBtn.textContent = "Creating workspace...";
            try {
                const data = await apiRequest("/auth/signup", "POST", { email, password });
                localStorage.setItem("token", data.access_token);
                window.location.href = "dashboard.html";
            } catch (err) {
                errorMsg.textContent = err.message;
                submitBtn.disabled = false;
                submitBtn.textContent = "Create workspace";
            }
        });
    }
})();
