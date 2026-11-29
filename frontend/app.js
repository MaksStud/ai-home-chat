const chatContainer = document.getElementById("chat-container");
const queryInput = document.getElementById("query-input");
const sendBtn = document.getElementById("send-btn");

const PIPELINE_STEPS = [
    "Оновлюю дані з OLX…",
    "Декомпозиція запиту на підзапити…",
    "Паралельні RAG-ланцюжки: пошук у MongoDB + LLM…",
    "Оцінюю повноту відповіді…",
    "Генерую уточнюючі запити…",
    "Формую фінальну відповідь…",
    "Перевіряю відповідь на галюцинації…",
];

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

function toggleSettings() {
    document.getElementById("settings").classList.toggle("hidden");
}

function useChip(text) {
    queryInput.value = text;
    queryInput.focus();
    sendMessage();
}

function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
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

function renderMarkdown(target, md) {
    target.innerHTML = marked.parse(md || "Відповідь порожня.");
    enhanceBotBubble(target);
}

function appendMessage(role, content, isHtml = false) {
    const row = el("div", `message-row ${role}`);
    const avatar = el("div", "avatar", role === "user" ? "👤" : "🤖");
    const bubble = el("div", "bubble");
    if (isHtml) bubble.innerHTML = content;
    else bubble.textContent = content;

    if (role === "user") row.append(bubble, avatar);
    else row.append(avatar, bubble);

    chatContainer.appendChild(row);
    chatContainer.scrollTop = chatContainer.scrollHeight;
    return bubble;
}

function scoreClass(score) {
    if (score >= 75) return "good";
    if (score >= 50) return "warn";
    return "bad";
}

function renderHallucinationBadge(check) {
    const box = el("div", "verdict");
    if (!check || Object.keys(check).length === 0) return box;
    if (check.error) {
        box.classList.add("warn");
        box.textContent = "⚠ Перевірку на галюцинації не виконано: " + check.error;
        return box;
    }
    box.classList.add(check.consistent ? "good" : "bad");
    const title = el(
        "div",
        "verdict-title",
        (check.consistent ? "✅ Відповідь підтверджена контекстом" : "⚠ Виявлено непідтверджені твердження") +
            ` • обґрунтованість ${check.score}/100`
    );
    box.appendChild(title);
    if (check.issues && check.issues.length) {
        const ul = el("ul");
        check.issues.forEach((i) => ul.appendChild(el("li", "", i)));
        box.appendChild(ul);
    }
    return box;
}

function renderTrace(data) {
    const details = el("details", "trace");
    details.appendChild(el("summary", "", `Хід роботи графа • ${data.iterations} ітер. • оцінка ${data.score}/100`));

    if (data.fetch_report) {
        details.appendChild(el("h4", "", "Оновлення даних"));
        details.appendChild(el("p", "muted", data.fetch_report));
    }

    details.appendChild(el("h4", "", "Декомпозиція запиту"));
    const ol = el("ol", "subqueries");
    (data.sub_queries || []).forEach((q) => ol.appendChild(el("li", "", q)));
    details.appendChild(ol);

    details.appendChild(el("h4", "", "Оцінки по ітераціях"));
    (data.score_history || []).forEach((h) => {
        const row = el("div", "score-row");
        row.appendChild(el("span", "score-label", `Ітерація ${h.iteration}`));
        const bar = el("div", "score-bar");
        const fill = el("div", `score-fill ${scoreClass(h.score)}`);
        fill.style.width = Math.max(2, h.score) + "%";
        bar.appendChild(fill);
        row.appendChild(bar);
        row.appendChild(el("span", "score-value", `${h.score}`));
        details.appendChild(row);
        if (h.reasoning) details.appendChild(el("p", "muted small", h.reasoning));
    });

    details.appendChild(el("h4", "", "Відповіді паралельних RAG-ланцюжків"));
    (data.sub_results || []).forEach((r) => {
        const sub = el("details", "subresult");
        sub.appendChild(el("summary", "", `[ітер. ${r.iteration}] ${r.query}`));
        const body = el("div", "subresult-body");
        renderMarkdown(body, r.answer);
        sub.appendChild(body);
        if (r.sources && r.sources.length) {
            const src = el("div", "sources");
            src.appendChild(el("span", "muted small", "Джерела: "));
            r.sources.forEach((s) => {
                const a = el("a", "source-chip", `${s.name || s.document_id} • ${s.score}`);
                a.href = s.url || "#";
                a.target = "_blank";
                a.rel = "noopener noreferrer";
                a.title = `document_id=${s.document_id}, chunk_id=${s.chunk_id}`;
                src.appendChild(a);
            });
            sub.appendChild(src);
        }
        details.appendChild(sub);
    });

    if ((data.answer_versions || []).length > 1) {
        details.appendChild(el("h4", "", "Відхилені версії відповіді"));
        data.answer_versions.slice(0, -1).forEach((v, idx) => {
            const sub = el("details", "subresult");
            sub.appendChild(el("summary", "", `Версія ${idx + 1} • обґрунтованість ${v.check.score}/100`));
            const body = el("div", "subresult-body");
            renderMarkdown(body, v.answer);
            sub.appendChild(body);
            sub.appendChild(renderHallucinationBadge(v.check));
            details.appendChild(sub);
        });
    }
    return details;
}

function readNumber(id) {
    const v = parseInt(document.getElementById(id).value, 10);
    return Number.isFinite(v) ? v : null;
}

async function sendMessage() {
    const query = queryInput.value.trim();
    if (!query || sendBtn.disabled) return;

    appendMessage("user", query);
    queryInput.value = "";
    queryInput.style.height = "48px";
    sendBtn.disabled = true;

    const bubble = appendMessage(
        "bot",
        `<div class="typing-indicator">
            <div class="dots"><span></span><span></span><span></span></div>
            <span class="step-label">${PIPELINE_STEPS[0]}</span>
        </div>`,
        true
    );
    const stepLabel = bubble.querySelector(".step-label");
    let step = 0;
    const timer = setInterval(() => {
        step = Math.min(step + 1, PIPELINE_STEPS.length - 1);
        stepLabel.textContent = PIPELINE_STEPS[step];
    }, 6000);

    try {
        const res = await fetch("/graph/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                query,
                fetch_fresh: document.getElementById("opt-fetch").checked,
                min_score: readNumber("opt-min-score"),
                max_iterations: readNumber("opt-max-iter"),
            }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Помилка запиту до сервера");

        bubble.innerHTML = "";
        bubble.appendChild(renderHallucinationBadge(data.hallucination_check));
        const answer = el("div", "answer");
        renderMarkdown(answer, data.answer);
        bubble.appendChild(answer);
        bubble.appendChild(renderTrace(data));
    } catch (err) {
        bubble.textContent = "Помилка: " + err.message;
    } finally {
        clearInterval(timer);
        sendBtn.disabled = false;
        chatContainer.scrollTop = chatContainer.scrollHeight;
    }
}

async function resetChat() {
    try {
        await fetch("/reset", { method: "POST" });
    } catch (e) {
        /* ігноруємо */
    }
    chatContainer.innerHTML = `
        <div class="message-row bot">
            <div class="avatar">🤖</div>
            <div class="bubble">
                Історію діалогу очищено. Напишіть новий запит для пошуку нерухомості!
            </div>
        </div>
    `;
}
