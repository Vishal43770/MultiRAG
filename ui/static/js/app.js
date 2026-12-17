/**
 * Multi-RAG UI Application Controller
 * Enterprise Dark/Light Theme, SSE Streaming, Thinking Timeline, Sources Drawer & Token Telemetry.
 */

let currentConvId = localStorage.getItem("current_conv_id") || "new_chat";
const userId = "default_user";

const threadEl = document.getElementById("thread-id");
if (threadEl) {
  threadEl.innerText = currentConvId;
}

const SVG_ICONS = {
  sun: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"></circle><line x1="12" y1="1" x2="12" y2="3"></line><line x1="12" y1="21" x2="12" y2="23"></line><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line><line x1="1" y1="12" x2="3" y2="12"></line><line x1="21" y1="12" x2="23" y2="12"></line><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line></svg>`,
  moon: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>`,
  copy: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>`,
  check: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>`,
  refresh: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"></polyline><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path></svg>`,
  thumbUp: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"></path></svg>`,
  thumbDown: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3zm7-13h2.67A2.31 2.31 0 0 1 22 4v7a2.31 2.31 0 0 1-2.33 2H17"></path></svg>`,
  chat: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>`,
  trash: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"></polyline><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"></path><path d="M10 11v6"></path><path d="M14 11v6"></path></svg>`,
};

/* ==========================================================================
   Theme Management (Light / Dark)
   ========================================================================== */
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("multirag_theme", theme);
  const iconEl = document.getElementById("theme-icon");
  const labelEl = document.getElementById("theme-label");
  if (iconEl) iconEl.innerHTML = theme === "dark" ? SVG_ICONS.sun : SVG_ICONS.moon;
  if (labelEl) labelEl.textContent = theme === "dark" ? "Light" : "Dark";
}

function toggleTheme() {
  const current = document.documentElement.getAttribute("data-theme") || "dark";
  applyTheme(current === "dark" ? "light" : "dark");
}

applyTheme(localStorage.getItem("multirag_theme") || "dark");

/* ==========================================================================
   Utilities
   ========================================================================== */
function formatNum(n) {
  return Number(n || 0).toLocaleString("en-US");
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function highlightJson(obj) {
  const raw = escapeHtml(JSON.stringify(obj, null, 2));
  return raw.replace(
    /(&quot;(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\&quot;])*&quot;(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)/g,
    function (match) {
      let cls = "json-num";
      if (/^&quot;/.test(match)) {
        cls = /:$/.test(match) ? "json-key" : "json-str";
      } else if (/true|false|null/.test(match)) {
        cls = "json-bool";
      }
      return `<span class="${cls}">${match}</span>`;
    }
  );
}

async function copyText(text) {
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch (e) {}
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
    return true;
  } catch (e) {
    return false;
  }
}

/* ==========================================================================
   Sidebar & Conversation Threads
   ========================================================================== */
async function loadConversations() {
  try {
    const res = await fetch(`/api/conversations?user_id=${userId}`);
    const data = await res.json();
    const list = document.getElementById("conv-list");
    if (!list) return;

    list.innerHTML = "";
    if (data.conversations) {
      data.conversations.forEach((c) => {
        const div = document.createElement("div");
        div.className = `conv-item ${c.id === currentConvId ? "active" : ""}`;
        div.innerHTML = `
          <div class="conv-item-label" onclick="switchConv('${c.id}')">
            ${SVG_ICONS.chat}
            <span>${escapeHtml(c.id)} (${c.message_count})</span>
          </div>
          <button type="button" class="del-btn" onclick="deleteConv('${c.id}', event)" title="Delete thread">
            ${SVG_ICONS.trash}
          </button>
        `;
        list.appendChild(div);
      });
    }
  } catch (e) {
    console.error("Error loading conversations:", e);
  }
}

async function switchConv(id) {
  currentConvId = id;
  localStorage.setItem("current_conv_id", id);
  if (threadEl) threadEl.innerText = id;

  const thread = document.getElementById("chat-thread");
  if (thread) thread.innerHTML = "";

  try {
    const res = await fetch(`/api/conversations/${id}`);
    const data = await res.json();
    if (data.messages) {
      data.messages.forEach((m) => {
        appendMessage(m.role, m.content, m.metadata);
      });
    }
  } catch (e) {
    console.error("Error switching conversation:", e);
  }
  loadConversations();
}

function startNewChat() {
  currentConvId = "new_chat";
  localStorage.removeItem("current_conv_id");
  if (threadEl) threadEl.innerText = "new_chat";
  const thread = document.getElementById("chat-thread");
  if (thread) thread.innerHTML = "";
  loadConversations();
}

function toggleSidebar() {
  const sidebar = document.getElementById("sidebar");
  if (!sidebar) return;
  sidebar.classList.toggle("collapsed");
  localStorage.setItem("sidebar_collapsed", sidebar.classList.contains("collapsed") ? "true" : "false");
}

document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "b") {
    e.preventDefault();
    toggleSidebar();
  }
});

if (localStorage.getItem("sidebar_collapsed") === "true") {
  const sidebar = document.getElementById("sidebar");
  if (sidebar) sidebar.classList.add("collapsed");
}

async function deleteConv(id, event) {
  event.stopPropagation();
  if (confirm(`Delete conversation '${id}'?`)) {
    try {
      await fetch(`/api/conversations/${id}?user_id=${userId}`, { method: "DELETE" });
      if (id === currentConvId) {
        startNewChat();
      } else {
        loadConversations();
      }
    } catch (e) {
      console.error("Error deleting conversation:", e);
    }
  }
}

/* ==========================================================================
   Markdown Rendering & Code Copy Buttons
   ========================================================================== */
function formatMarkdown(text) {
  if (!text) return "";
  let raw = String(text);
  raw = raw.replace(/^[ \t]*•[ \t]+/gm, "- ");
  raw = raw.replace(/\n([ \t]*)(#{1,4}[ \t]+)/g, "\n\n$1$2");

  if (typeof marked !== "undefined") {
    try {
      const parseFn = marked.parse || marked;
      if (typeof parseFn === "function") {
        return parseFn(raw, { gfm: true, breaks: true });
      }
    } catch (e) {
      console.warn("Marked parser error:", e);
    }
  }

  let html = escapeHtml(raw);
  html = html.replace(/```([\s\S]*?)```/g, "<pre><code>$1</code></pre>");
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\r?\n/g, "<br>");
  return html;
}

function attachCopyButtons(container) {
  if (!container) return;
  container.querySelectorAll("pre").forEach((pre) => {
    if (pre.querySelector(".copy-code-btn")) return;

    const btn = document.createElement("button");
    btn.className = "copy-code-btn";
    btn.type = "button";
    btn.innerHTML = `${SVG_ICONS.copy} <span>Copy</span>`;
    btn.title = "Copy code";

    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const code = pre.querySelector("code");
      const textToCopy = (code ? code.innerText : pre.innerText).trim();
      if (await copyText(textToCopy)) {
        btn.innerHTML = `${SVG_ICONS.check} <span>Copied</span>`;
        btn.classList.add("copied");
        setTimeout(() => {
          btn.innerHTML = `${SVG_ICONS.copy} <span>Copy</span>`;
          btn.classList.remove("copied");
        }, 1800);
      }
    });

    pre.appendChild(btn);
  });
}

/* ==========================================================================
   Append Static / History Message
   ========================================================================== */
function appendMessage(role, text, msgMeta = null) {
  const thread = document.getElementById("chat-thread");
  if (!thread) return;

  const row = document.createElement("div");
  if (role === "user") {
    row.className = "chat-row user-row fade-slide-in";
    row.innerHTML = `<div class="user-bubble">${escapeHtml(text)}</div>`;
  } else {
    row.className = "chat-row assistant-row fade-slide-in";
    const cardEl = document.createElement("article");
    cardEl.className = "assistant-card";
    row.appendChild(cardEl);

    const hasTelemetry = msgMeta && (
      (msgMeta.thinking_steps && msgMeta.thinking_steps.length > 0) ||
      msgMeta.tokens ||
      (msgMeta.chips && msgMeta.chips.length > 0) ||
      (msgMeta.meta && msgMeta.meta.model_used)
    );

    if (hasTelemetry && window.ThinkingComponent && msgMeta.thinking_steps && msgMeta.thinking_steps.length > 0) {
      const thinkingComponent = new window.ThinkingComponent();
      thinkingComponent.mount(cardEl);
      msgMeta.thinking_steps.forEach((step) => thinkingComponent.addStep(step));
      thinkingComponent.finish();
      thinkingComponent.collapse();
    }

    const proseEl = document.createElement("div");
    proseEl.className = "prose-content js-prose-view";
    proseEl.innerHTML = formatMarkdown(text);
    cardEl.appendChild(proseEl);

    if (hasTelemetry) {
      const rawViewEl = document.createElement("div");
      rawViewEl.className = "raw-payload-view js-raw-view";
      cardEl.appendChild(rawViewEl);

      buildCardFooterAndDrawer(cardEl, proseEl, rawViewEl, {
        queryText: msgMeta.query || "",
        rawAnswer: text,
        metaData: msgMeta.meta || null,
        toolChips: msgMeta.chips || null,
        tokens: msgMeta.tokens || null,
        latencyMs: msgMeta.latency_ms || 0,
      });
    }

    attachCopyButtons(row);
  }

  thread.appendChild(row);
  thread.scrollTop = thread.scrollHeight;
}

/* ==========================================================================
   Card Footer & Telemetry Wiring
   ========================================================================== */
function buildCardFooterAndDrawer(cardEl, proseEl, rawViewEl, options) {
  const { queryText, rawAnswer, metaData, toolChips, tokens, latencyMs } = options;
  const sources = metaData?.sources || [];
  const images = metaData?.images || [];

  const inTok = tokens?.input ?? 0;
  const outTok = tokens?.output ?? 0;
  const totalTok = tokens?.total ?? inTok + outTok;
  const promptTok = tokens?.prompt_tokens ?? inTok;
  const contextTok = tokens?.context_tokens ?? 0;
  const tokPerSec = tokens?.tokens_per_sec ?? 0;

  const safeTotal = Math.max(1, totalTok);
  const promptPct = promptTok > 0 ? Math.max(4, Math.round((promptTok / safeTotal) * 100)) : 0;
  const outPct = outTok > 0 ? Math.max(6, Math.round((outTok / safeTotal) * 100)) : 0;
  const ctxPct = contextTok > 0 ? Math.max(6, 100 - promptPct - outPct) : 0;

  // Populate Raw JSON Payload View
  const rawPayload = {
    model: metaData?.model_used || "qwen3.8-27b",
    latency_ms: latencyMs || 0,
    tokens: {
      prompt_tokens: promptTok,
      context_tokens: contextTok,
      input_tokens: inTok,
      output_tokens: outTok,
      total_tokens: totalTok,
      tokens_per_sec: tokPerSec,
    },
    retrieval_chips: toolChips || [],
    sources: sources.map((s) => ({
      source: s.source,
      page: s.page_number,
      score: s.score,
      method: s.method,
    })),
    response_markdown: rawAnswer,
  };

  rawViewEl.innerHTML = `
    <div class="raw-header">
      <span>application/json &middot; rag telemetry payload</span>
      <span>${formatNum(totalTok)} tokens</span>
    </div>
    <pre class="raw-pre"><code>${highlightJson(rawPayload)}</code></pre>
  `;

  // Engine tag pills
  const engineTagsHtml =
    toolChips && toolChips.length > 0
      ? `<div class="engine-tags">${toolChips
          .map((c) => `<span class="engine-tag">${escapeHtml(c.label)}</span>`)
          .join("")}</div>`
      : "";

  const sourcesPillHtml =
    window.ContextCardsComponent && sources.length > 0
      ? window.ContextCardsComponent.renderPill(sources)
      : "";

  const latencyStr = latencyMs ? `${(latencyMs / 1000).toFixed(1)}s` : "";

  const footerEl = document.createElement("div");
  footerEl.className = "card-footer";
  footerEl.innerHTML = `
    <div class="footer-left">
      <button type="button" class="ghost-icon-btn js-copy-btn" title="Copy response">
        ${SVG_ICONS.copy}
      </button>
      <button type="button" class="ghost-icon-btn js-regen-btn" title="Regenerate response">
        ${SVG_ICONS.refresh}
      </button>
      <button type="button" class="ghost-icon-btn js-thumb-up" title="Helpful" aria-pressed="false">
        ${SVG_ICONS.thumbUp}
      </button>
      <button type="button" class="ghost-icon-btn js-thumb-down" title="Not helpful" aria-pressed="false">
        ${SVG_ICONS.thumbDown}
      </button>
      ${sourcesPillHtml}
      ${engineTagsHtml}
    </div>

    <div class="token-telemetry-wrap js-token-wrap">
      <button type="button" class="token-pill js-token-btn" aria-expanded="false" title="Click or hover for token breakdown">
        <span class="tok-in">&uarr; ${formatNum(inTok)} in</span>
        <span class="tok-sep">&middot;</span>
        <span class="tok-out">&darr; ${formatNum(outTok)} out</span>
        <span class="tok-sep">&middot;</span>
        <span class="tok-total">&Sigma; ${formatNum(totalTok)} total</span>
        ${latencyStr ? `<span class="tok-sep">&middot;</span><span>${latencyStr}</span>` : ""}
      </button>

      <div class="token-popover" role="tooltip">
        <div class="popover-head">
          <span class="popover-title">Token Usage Telemetry</span>
          <span class="popover-speed">${tokPerSec} tok/s</span>
        </div>
        <div class="tok-bar" aria-hidden="true">
          <div class="tok-bar-seg prompt" style="width:${promptPct}%"></div>
          <div class="tok-bar-seg context" style="width:${ctxPct}%"></div>
          <div class="tok-bar-seg output" style="width:${outPct}%"></div>
        </div>
        <div class="popover-rows">
          <div class="popover-row">
            <span class="popover-row-label"><span class="legend-dot prompt"></span>Prompt &amp; history</span>
            <span class="popover-row-val">${formatNum(promptTok)}</span>
          </div>
          <div class="popover-row">
            <span class="popover-row-label"><span class="legend-dot context"></span>Retrieved RAG context</span>
            <span class="popover-row-val">${formatNum(contextTok)}</span>
          </div>
          <div class="popover-row">
            <span class="popover-row-label"><span class="legend-dot output"></span>Output completion</span>
            <span class="popover-row-val">${formatNum(outTok)}</span>
          </div>
          <div class="popover-divider"></div>
          <div class="popover-row total-row">
            <span>Total tokens</span>
            <span class="popover-row-val">${formatNum(totalTok)}</span>
          </div>
        </div>
      </div>
    </div>
  `;

  cardEl.appendChild(footerEl);

  // Append expandable Sources Drawer if sources or images exist
  if (window.ContextCardsComponent && (sources.length > 0 || images.length > 0)) {
    const drawerHtml = window.ContextCardsComponent.renderDrawer(sources, images);
    if (drawerHtml) {
      const wrapper = document.createElement("div");
      wrapper.innerHTML = drawerHtml;
      const drawerEl = wrapper.firstElementChild;
      cardEl.appendChild(drawerEl);

      const toggleBtn = footerEl.querySelector(".js-sources-toggle");
      const closeBtn = drawerEl.querySelector(".js-drawer-close");
      const setDrawerOpen = (open) => {
        if (toggleBtn) {
          toggleBtn.setAttribute("aria-expanded", String(open));
          toggleBtn.classList.toggle("is-open", open);
        }
        drawerEl.classList.toggle("is-open", open);
      };

      if (toggleBtn) {
        toggleBtn.addEventListener("click", () => {
          const isOpen = toggleBtn.getAttribute("aria-expanded") === "true";
          setDrawerOpen(!isOpen);
        });
      }
      if (closeBtn) {
        closeBtn.addEventListener("click", () => setDrawerOpen(false));
      }
    }
  }

  // Bind Raw JSON Toggle (from top-right action bar)
  const rawBtn = cardEl.querySelector(".js-raw-btn");
  if (rawBtn) {
    rawBtn.addEventListener("click", () => {
      const showingRaw = rawViewEl.classList.toggle("is-visible");
      proseEl.style.display = showingRaw ? "none" : "";
      rawBtn.classList.toggle("is-active", showingRaw);
      rawBtn.setAttribute("aria-pressed", String(showingRaw));
    });
  }

  // Bind Copy Buttons (top-right + footer)
  cardEl.querySelectorAll(".js-copy-btn").forEach((btn) => {
    let resetTimer = null;
    btn.addEventListener("click", async () => {
      const text = rawViewEl.classList.contains("is-visible")
        ? JSON.stringify(rawPayload, null, 2)
        : rawAnswer;
      if (await copyText(text)) {
        btn.innerHTML = SVG_ICONS.check;
        btn.classList.add("is-copied");
        clearTimeout(resetTimer);
        resetTimer = setTimeout(() => {
          btn.innerHTML = SVG_ICONS.copy;
          btn.classList.remove("is-copied");
        }, 1700);
      }
    });
  });

  // Bind Regenerate button
  const regenBtn = footerEl.querySelector(".js-regen-btn");
  if (regenBtn && queryText) {
    regenBtn.addEventListener("click", () => {
      const input = document.getElementById("query-input");
      if (input) {
        input.value = queryText;
        sendQuery({ bypassCache: true });
      }
    });
  }

  // Bind Thumbs Up / Down
  const upBtn = footerEl.querySelector(".js-thumb-up");
  const downBtn = footerEl.querySelector(".js-thumb-down");
  const toggleThumb = (target, other) => {
    const next = target.getAttribute("aria-pressed") !== "true";
    target.setAttribute("aria-pressed", String(next));
    target.classList.toggle("is-active", next);
    if (next) {
      other.setAttribute("aria-pressed", "false");
      other.classList.remove("is-active");
    }
  };
  if (upBtn && downBtn) {
    upBtn.addEventListener("click", () => toggleThumb(upBtn, downBtn));
    downBtn.addEventListener("click", () => toggleThumb(downBtn, upBtn));
  }

  // Bind Token Telemetry Click Pinning
  const tokenWrap = footerEl.querySelector(".js-token-wrap");
  const tokenBtn = footerEl.querySelector(".js-token-btn");
  if (tokenWrap && tokenBtn) {
    tokenBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const pinned = tokenWrap.classList.toggle("is-pinned");
      tokenBtn.setAttribute("aria-expanded", String(pinned));
    });
    document.addEventListener("click", (e) => {
      if (!tokenWrap.contains(e.target)) {
        tokenWrap.classList.remove("is-pinned");
        tokenBtn.setAttribute("aria-expanded", "false");
      }
    });
  }
}

/* ==========================================================================
   Send Query & Stream SSE
   ========================================================================== */
async function sendQuery(options = {}) {
  const bypassCache = Boolean(options?.bypassCache);
  const input = document.getElementById("query-input");
  if (!input) return;

  const query = input.value.trim();
  if (!query) return;

  appendMessage("user", query);
  input.value = "";

  const thread = document.getElementById("chat-thread");

  // Create Assistant Card immediately
  const row = document.createElement("div");
  row.className = "chat-row assistant-row fade-slide-in";
  const cardEl = document.createElement("article");
  cardEl.className = "assistant-card";
  row.appendChild(cardEl);
  thread.appendChild(row);

  let thinkingComponent = null;
  if (window.ThinkingComponent) {
    thinkingComponent = new window.ThinkingComponent();
    thinkingComponent.mount(cardEl);
  }

  const proseEl = document.createElement("div");
  proseEl.className = "prose-content js-prose-view";
  proseEl.innerHTML = `<span class="typing-cursor">|</span>`;
  cardEl.appendChild(proseEl);

  const rawViewEl = document.createElement("div");
  rawViewEl.className = "raw-payload-view js-raw-view";
  cardEl.appendChild(rawViewEl);

  thread.scrollTop = thread.scrollHeight;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: query,
        user_id: userId,
        conversation_id: currentConvId === "new_chat" ? null : currentConvId,
        similarity_threshold: 0.75,
        stream: true,
        bypass_cache: bypassCache,
      }),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      if (thinkingComponent) thinkingComponent.finish();
      proseEl.innerHTML = `<p style="color:var(--accent-danger);">Error (${res.status}): ${escapeHtml(errData.detail || "Failed to generate response")}</p>`;
      return;
    }

    let accumulatedText = "";
    let metaData = null;
    let toolChips = null;
    let doneTokens = null;
    let doneLatencyMs = 0;

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop();

      for (const block of blocks) {
        const trimmed = block.trim();
        if (!trimmed.startsWith("data: ")) continue;
        const jsonStr = trimmed.replace(/^data:\s*/, "");
        if (!jsonStr) continue;

        try {
          const packet = JSON.parse(jsonStr);

          if (packet.type === "thinking") {
            if (thinkingComponent) {
              thinkingComponent.addStep(packet);
              thread.scrollTop = thread.scrollHeight;
            }
          } else if (packet.type === "chips") {
            toolChips = packet.chips;
          } else if (packet.type === "meta") {
            metaData = packet;
            if (packet.conversation_id) {
              currentConvId = packet.conversation_id;
              localStorage.setItem("current_conv_id", currentConvId);
              if (threadEl) threadEl.innerText = currentConvId;
            }
          } else if (packet.type === "delta") {
            if (thinkingComponent) thinkingComponent.finish();
            accumulatedText += packet.content;
            proseEl.innerHTML = formatMarkdown(accumulatedText) + `<span class="typing-cursor">|</span>`;
            thread.scrollTop = thread.scrollHeight;
          } else if (packet.type === "done") {
            doneLatencyMs = packet.latency_ms || 0;
            doneTokens = packet.tokens || null;
          } else if (packet.type === "error") {
            if (thinkingComponent) thinkingComponent.finish();
            const isRateLimit =
              (packet.detail || "").toLowerCase().includes("rate_limit") ||
              (packet.detail || "").includes("429");
            accumulatedText = isRateLimit
              ? "**Rate Limit Notice**: The Groq API token quota was temporarily reached. Please wait a few seconds and click Regenerate."
              : `**Service Notice**: ${packet.detail || "Unable to complete generation."}`;
            proseEl.innerHTML = formatMarkdown(accumulatedText);
          }
        } catch (parseErr) {
          console.warn("Error parsing SSE JSON:", parseErr, jsonStr);
        }
      }
    }

    if (thinkingComponent) {
      thinkingComponent.finish();
      thinkingComponent.collapse();
    }
    proseEl.innerHTML = formatMarkdown(accumulatedText);
    attachCopyButtons(proseEl);

    buildCardFooterAndDrawer(cardEl, proseEl, rawViewEl, {
      queryText: query,
      rawAnswer: accumulatedText,
      metaData,
      toolChips,
      tokens: doneTokens,
      latencyMs: doneLatencyMs,
    });

    thread.scrollTop = thread.scrollHeight;
    loadConversations();
  } catch (e) {
    if (thinkingComponent) thinkingComponent.finish();
    proseEl.innerHTML = `<p style="color:var(--accent-danger);">Network error communicating with backend: ${escapeHtml(String(e))}</p>`;
  }
}

/* ==========================================================================
   Document Upload
   ========================================================================== */
async function uploadFile(picker) {
  if (!picker.files || !picker.files[0]) return;
  const file = picker.files[0];
  const formData = new FormData();
  formData.append("file", file);
  formData.append("user_id", userId);

  appendMessage("assistant", `Uploading and analyzing **${file.name}**...`);
  try {
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      appendMessage("assistant", `Upload failed: ${data.detail || JSON.stringify(data)}`);
    } else if (data.status === "already_indexed") {
      appendMessage("assistant", `**${data.filename}**: ${data.message}`);
    } else {
      appendMessage(
        "assistant",
        `**${data.filename}** indexed into pgvector and Neo4j (${data.chunks_indexed} chunks). SHA-256: \`${data.file_hash}\``
      );
    }
  } catch (e) {
    appendMessage("assistant", `Upload failed: ${e}`);
  }
  picker.value = "";
}

loadConversations();
