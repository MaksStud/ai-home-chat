const chatContainer = document.getElementById("chat-container");
const queryInput = document.getElementById("query-input");
const sendBtn = document.getElementById("send-btn");

queryInput.addEventListener("input", () => {
    queryInput.style.height = "auto";
    queryInput.style.height = Math.min(queryInput.scrollHeight, 150) + "px";
});

queryInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});

function useChip(text) {
    queryInput.value = text;
    queryInput.focus();
    sendMessage();
}

function isImageUrl(url) {
    if (!url) return false;
    const lower = url.toLowerCase();
    return (
        lower.includes("olxcdn.com") ||
        lower.includes("/image;") ||
        /\.(jpg|jpeg|png|webp|gif)(\?.*)?$/.test(lower)
    );
}

function enhanceBotBubble(bubble) {
    bubble.querySelectorAll("img").forEach((img) => {
        img.classList.add("apartment-photo");
        img.loading = "lazy";
        img.referrerPolicy = "no-referrer";
    });

    bubble.querySelectorAll("a").forEach((a) => {
        a.target = "_blank";
        a.rel = "noopener noreferrer";

        // Якщо модель повернула посилання на фото як звичайний лінк [Фото](...), рендеримо картинку
        if (isImageUrl(a.href) && !a.querySelector("img")) {
            const img = document.createElement("img");
            img.src = a.href;
            img.alt = a.textContent || "Фото квартири";
            img.className = "apartment-photo";
            img.loading = "lazy";
            img.referrerPolicy = "no-referrer";
            a.replaceWith(img);
        }
    });
}

function appendMessage(role, content, isHtml = false) {
    const row = document.createElement("div");
    row.className = `message-row ${role}`;

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = role === "user" ? "👤" : "🤖";

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    if (isHtml) {
        bubble.innerHTML = content;
    } else {
        bubble.textContent = content;
    }

    if (role === "user") {
        row.appendChild(bubble);
        row.appendChild(avatar);
    } else {
        row.appendChild(avatar);
        row.appendChild(bubble);
    }

    chatContainer.appendChild(row);
    chatContainer.scrollTop = chatContainer.scrollHeight;
    return bubble;
}

async function sendMessage() {
    const query = queryInput.value.trim();
    if (!query || sendBtn.disabled) return;

    appendMessage("user", query);
    queryInput.value = "";
    queryInput.style.height = "48px";
    sendBtn.disabled = true;

    const loadingBubble = appendMessage(
        "bot",
        `<div class="typing-indicator">
            <div class="dots"><span></span><span></span><span></span></div>
            <span>Аналізую запит та шукаю квартири на OLX...</span>
        </div>`,
        true
    );

    try {
        const res = await fetch("/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query }),
        });

        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.detail || "Помилка запиту до сервера");
        }

        loadingBubble.innerHTML = marked.parse(data.answer || "Відповідь порожня.");
        enhanceBotBubble(loadingBubble);
    } catch (err) {
        loadingBubble.textContent = "Помилка: " + err.message;
    } finally {
        sendBtn.disabled = false;
        chatContainer.scrollTop = chatContainer.scrollHeight;
    }
}

async function resetChat() {
    await fetch("/reset", { method: "POST" });
    chatContainer.innerHTML = `
        <div class="message-row bot">
            <div class="avatar">🤖</div>
            <div class="bubble">
                Історію діалогу очищено. Напишіть новий запит для пошуку нерухомості!
            </div>
        </div>
    `;
}
