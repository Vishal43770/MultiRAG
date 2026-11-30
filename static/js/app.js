/**
 * Multi-RAG Client Application Logic
 */

let currentConvId = localStorage.getItem("current_conv_id") || "chat_" + Math.random().toString(36).substring(2, 8);
const userId = "default_user";

// Initialize Active Thread display
const threadEl = document.getElementById("thread-id");
if (threadEl) {
  threadEl.innerText = currentConvId;
}

/**
 * Fetch and populate conversation threads in sidebar
 */
async function loadConversations() {
  try {
    const res = await fetch(`/api/conversations?user_id=${userId}`);
    const data = await res.json();
    const list = document.getElementById("conv-list");
    if (!list) return;

    list.innerHTML = "";
    if (data.conversations) {
      data.conversations.forEach(c => {
        const div = document.createElement("div");
        div.className = `conv-item ${c.id === currentConvId ? 'active' : ''}`;
        div.innerHTML = `
          <span onclick="switchConv('${c.id}')">💬 ${c.id} (${c.message_count} msgs)</span>
          <span class="del-btn" onclick="deleteConv('${c.id}', event)" title="Delete thread">🗑️</span>
        `;
        list.appendChild(div);
      });
    }
  } catch (e) {
    console.error("Error loading conversations:", e);
  }
}

/**
 * Switch to an existing conversation thread
 */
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
      data.messages.forEach(m => {
        appendMessage(m.role, m.content);
      });
    }
  } catch (e) {
    console.error("Error switching conversation:", e);
  }
  loadConversations();
}

/**
 * Start a fresh conversation thread
 */
function startNewChat() {
  const newId = "chat_" + Math.random().toString(36).substring(2, 8);
  switchConv(newId);
}

/**
 * Expand or collapse the sidebar
 */
function toggleSidebar() {
  const sidebar = document.getElementById("sidebar");
  if (!sidebar) return;
  sidebar.classList.toggle("collapsed");
  const isCollapsed = sidebar.classList.contains("collapsed");
  localStorage.setItem("sidebar_collapsed", isCollapsed ? "true" : "false");
}

// Bind Ctrl+B / Cmd+B keyboard shortcut for sidebar toggle
document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "b") {
    e.preventDefault();
    toggleSidebar();
  }
});

// Restore sidebar state from previous session
if (localStorage.getItem("sidebar_collapsed") === "true") {
  const sidebar = document.getElementById("sidebar");
  if (sidebar) sidebar.classList.add("collapsed");
}

/**
 * Hard delete a conversation
 */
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

/**
 * Professional Markdown Parser with marked.js & clean pre-formatting
 */
function formatMarkdown(text) {
  if (!text) return "";
  let raw = String(text);

  // 1. Normalize unicode bullet characters at start of line to standard markdown list syntax
  raw = raw.replace(/^[ \t]*•[ \t]+/gm, "- ");
  // 2. Ensure distinct markdown sections have clean spacing
  raw = raw.replace(/\n([ \t]*)(#{1,4}[ \t]+)/g, "\n\n$1$2");

  if (typeof marked !== "undefined") {
    try {
      const parseFn = marked.parse || marked;
      if (typeof parseFn === "function") {
        return parseFn(raw, {
          gfm: true,
          breaks: true
        });
      }
    } catch (e) {
      console.warn("Marked parser error, falling back:", e);
    }
  }

  // Fallback regex parser with correct newline and heading parsing
  let html = raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

  // Code blocks
  html = html.replace(/```([\s\S]*?)```/g, '<pre><code>$1</code></pre>');
  html = html.replace(/`([^`]+)`/g, '<code style="background:#21262d;padding:2px 6px;border-radius:4px;font-size:0.88em;">$1</code>');

  // Headings
  html = html.replace(/^### (.*$)/gim, '<h3 style="color:#58a6ff;margin:14px 0 6px 0;">$1</h3>');
  html = html.replace(/^## (.*$)/gim, '<h2 style="color:#58a6ff;margin:16px 0 8px 0;">$1</h2>');
  html = html.replace(/^# (.*$)/gim, '<h1 style="color:#58a6ff;margin:18px 0 10px 0;">$1</h1>');

  // Bold & Italic
  html = html.replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');
  html = html.replace(/\*([^*]+)\*/g, '<i>$1</i>');

  // Lists
  html = html.replace(/^\s*[-•*]\s+(.+)$/gm, '<li style="margin-left: 20px;">$1</li>');
  html = html.replace(/^\s*(\d+)\.\s+(.+)$/gm, '<li style="margin-left: 20px;" value="$1">$2</li>');

  // Real newlines
  html = html.replace(/\r?\n/g, "<br>");

  return html;
}

/**
 * Attach sleek copy buttons to all code/command blocks in a container
 */
function attachCopyButtons(container) {
  if (!container) return;
  const preElements = container.querySelectorAll("pre");
  preElements.forEach((pre) => {
    if (pre.querySelector(".copy-code-btn")) return;

    const btn = document.createElement("button");
    btn.className = "copy-code-btn";
    btn.type = "button";
    btn.innerHTML = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg> Copy`;
    btn.title = "Copy command to clipboard";

    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const code = pre.querySelector("code");
      const textToCopy = (code ? code.innerText : pre.innerText).trim();
      try {
        await navigator.clipboard.writeText(textToCopy);
        btn.innerHTML = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#7ee787" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg> Copied!`;
        btn.classList.add("copied");
        setTimeout(() => {
          btn.innerHTML = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg> Copy`;
          btn.classList.remove("copied");
        }, 2000);
      } catch (err) {
        console.error("Failed to copy:", err);
      }
    });

    pre.appendChild(btn);
  });
}

/**
 * Build HTML for evidence, images, and metadata citations
 */
function buildEvidenceHtml(meta) {
  if (!meta) return "";
  let html = "";

  html += `<div class="meta-tag">⚡ ${meta.latency_ms || 0}ms • 🤖 ${meta.model_used || 'AI'} • ${meta.tokens?.total || 0} tokens</div>`;

  // 1. Collect all referenced image URLs from meta.images and meta.sources
  let allImages = [];
  if (meta.images && Array.isArray(meta.images)) {
    meta.images.forEach(img => {
      const url = img.startsWith("/") ? img : `/media/${img}`;
      if (!allImages.includes(url)) allImages.push(url);
    });
  }
  if (meta.sources && Array.isArray(meta.sources)) {
    meta.sources.forEach(s => {
      const src = (s.source || "").toLowerCase();
      if (src.endsWith(".png") || src.endsWith(".jpg") || src.endsWith(".jpeg") || src.endsWith(".webp") || src.endsWith(".gif")) {
        const imgUrl = `/media/${s.source}`;
        if (!allImages.includes(imgUrl)) allImages.push(imgUrl);
      }
    });
  }

  // 2. Render prominent image preview cards if any image was retrieved
  if (allImages.length > 0) {
    html += `<div class="image-evidence-box" style="margin-top: 10px; padding: 12px; background: #0d1117; border: 1px solid #388bfd; border-radius: 8px;">` +
            `<div class="image-evidence-header" style="font-size: 0.85rem; font-weight: 600; color: #58a6ff; margin-bottom: 8px; display: flex; align-items: center; gap: 6px;">` +
            `<span>🖼️ Referenced Visual Diagram / Evidence (${allImages.length})</span>` +
            `</div>` +
            `<div style="display: flex; flex-direction: column; gap: 10px;">` +
            allImages.map(imgUrl => `
              <div class="img-preview-card" style="border-radius: 6px; overflow: hidden; background: #000; border: 1px solid var(--border);">
                <a href="${imgUrl}" target="_blank" title="Click to open image in new tab">
                  <img src="${imgUrl}" alt="Retrieved Evidence" style="width: 100%; max-height: 450px; object-fit: contain; display: block; cursor: zoom-in;" />
                </a>
                <div class="img-preview-footer" style="padding: 6px 10px; font-size: 0.75rem; color: var(--muted); background: var(--card); display: flex; justify-content: space-between; align-items: center;">
                  <span style="font-family: monospace;">${imgUrl.split('/').pop()}</span>
                  <a href="${imgUrl}" target="_blank" style="color: #58a6ff; text-decoration: none;">🔍 Open full image</a>
                </div>
              </div>
            `).join("") +
            `</div></div>`;
  }

  // 3. Render text chunk evidence citations with Page Numbers and Tri-Hybrid method badges
  if (meta.sources && meta.sources.length > 0) {
    html += `<div class="sources-box">📑 Retrieved Evidence (${meta.sources.length} chunks):<br>` + 
            meta.sources.map(s => {
              const pageBadge = (s.page_number !== undefined && s.page_number !== null) 
                ? `<span style="color:#79c0ff;font-weight:600;margin-left:4px;">(Page ${s.page_number})</span>` 
                : "";
              const methodBadge = s.method 
                ? `<span style="font-size:0.7rem;padding:2px 6px;border-radius:4px;background:#21262d;color:#58a6ff;margin-left:6px;border:1px solid #30363d;">${s.method}</span>` 
                : "";
              return `• <b>${s.source}</b> ${pageBadge} (Match: ${(s.score*100).toFixed(0)}%)${methodBadge}`;
            }).join("<br>") + 
            `</div>`;
  }

  return html;
}

/**
 * Append a chat message to the visual thread
 */
function appendMessage(role, text, meta) {
  const thread = document.getElementById("chat-thread");
  if (!thread) return;

  const msg = document.createElement("div");
  msg.className = `msg ${role === 'user' ? 'user' : 'bot'}`;

  const formatted = formatMarkdown(text);
  let html = `<div class="bubble"><div class="bubble-content">${formatted}</div></div>`;

  if (meta) {
    html += buildEvidenceHtml(meta);
  }

  msg.innerHTML = html;
  thread.appendChild(msg);
  attachCopyButtons(msg);
  thread.scrollTop = thread.scrollHeight;
}

/**
 * Send user query to the RAG backend with Real-Time SSE Token Streaming
 */
async function sendQuery() {
  const input = document.getElementById("query-input");
  if (!input) return;

  const query = input.value.trim();
  if (!query) return;

  appendMessage("user", query);
  input.value = "";

  const thread = document.getElementById("chat-thread");

  // Show thinking indicator initially
  const thinking = document.createElement("div");
  thinking.id = "thinking-bubble";
  thinking.className = "msg bot";
  thinking.innerHTML = '<div class="bubble" style="color: var(--muted);">Thinking & retrieving documents... ⏳</div>';
  thread.appendChild(thinking);
  thread.scrollTop = thread.scrollHeight;

  try {
    const slider = document.getElementById("threshold-slider");
    const threshold = parseFloat(slider?.value || 70) / 100.0;

    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: query,
        user_id: userId,
        conversation_id: currentConvId,
        similarity_threshold: threshold,
        stream: true
      })
    });

    if (!res.ok) {
      const th = document.getElementById("thinking-bubble");
      if (th) th.remove();
      const errData = await res.json().catch(() => ({}));
      appendMessage("assistant", `❌ Error (${res.status}): ${errData.detail || 'Failed to generate response'}`);
      return;
    }

    let botMsgEl = null;
    let bubbleContentEl = null;
    let accumulatedText = "";
    let metaData = null;

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop(); // Retain partial chunk

      for (const block of blocks) {
        const trimmed = block.trim();
        if (!trimmed.startsWith("data: ")) continue;
        const jsonStr = trimmed.replace(/^data:\s*/, "");
        if (!jsonStr) continue;

        try {
          const packet = JSON.parse(jsonStr);

          // 1. Initial Metadata packet
          if (packet.type === "meta") {
            metaData = packet;
            if (packet.conversation_id) {
              currentConvId = packet.conversation_id;
              localStorage.setItem("current_conv_id", currentConvId);
              if (threadEl) threadEl.innerText = currentConvId;
            }
          }

          // 2. Token Delta packet
          else if (packet.type === "delta") {
            // First token arrived -> Remove thinking indicator and create bubble
            if (!botMsgEl) {
              const th = document.getElementById("thinking-bubble");
              if (th) th.remove();

              botMsgEl = document.createElement("div");
              botMsgEl.className = "msg bot";
              botMsgEl.innerHTML = `<div class="bubble"><div class="bubble-content"></div><span class="typing-cursor">▌</span></div>`;
              thread.appendChild(botMsgEl);
              bubbleContentEl = botMsgEl.querySelector(".bubble-content");
            }

            accumulatedText += packet.content;
            if (bubbleContentEl) {
              bubbleContentEl.innerHTML = formatMarkdown(accumulatedText);
              thread.scrollTop = thread.scrollHeight;
            }
          }

          // 3. Error packet
          else if (packet.type === "error") {
            console.error("Stream error packet:", packet.detail);
            if (!botMsgEl) {
              const th = document.getElementById("thinking-bubble");
              if (th) th.remove();
              botMsgEl = document.createElement("div");
              botMsgEl.className = "msg bot";
              botMsgEl.innerHTML = `<div class="bubble"><div class="bubble-content"></div></div>`;
              thread.appendChild(botMsgEl);
              bubbleContentEl = botMsgEl.querySelector(".bubble-content");
            }
            accumulatedText += `\n\n⚠️ *Stream interrupted: ${packet.detail}*`;
            if (bubbleContentEl) {
              bubbleContentEl.innerHTML = formatMarkdown(accumulatedText);
            }
          }

          // 4. Stream Done packet
          else if (packet.type === "done") {
            if (metaData) {
              metaData.latency_ms = packet.latency_ms;
              metaData.tokens = packet.tokens;
            }
            // Remove typing cursor immediately upon done packet
            if (botMsgEl) {
              const cursor = botMsgEl.querySelector(".typing-cursor");
              if (cursor) cursor.remove();
            }
          }
        } catch (parseErr) {
          console.warn("Error parsing SSE JSON:", parseErr, jsonStr);
        }
      }
    }

    // Finished stream: remove thinking bubble if still present
    const th = document.getElementById("thinking-bubble");
    if (th) th.remove();

    if (botMsgEl) {
      // Ensure typing cursor is removed
      const cursor = botMsgEl.querySelector(".typing-cursor");
      if (cursor) cursor.remove();

      // Final markdown formatting with copy buttons for code/commands
      if (bubbleContentEl) {
        bubbleContentEl.innerHTML = formatMarkdown(accumulatedText);
        attachCopyButtons(bubbleContentEl);
      }

      // Append meta badges, images, and retrieved evidence citations
      if (metaData) {
        const evidenceHtml = buildEvidenceHtml(metaData);
        if (evidenceHtml) {
          const evidenceDiv = document.createElement("div");
          evidenceDiv.innerHTML = evidenceHtml;
          botMsgEl.appendChild(evidenceDiv);
        }
      }
      thread.scrollTop = thread.scrollHeight;
    } else if (accumulatedText) {
      appendMessage("assistant", accumulatedText, metaData);
    }

    loadConversations();
  } catch (e) {
    const th = document.getElementById("thinking-bubble");
    if (th) th.remove();
    appendMessage("assistant", "❌ Network error communicating with backend: " + e);
  }
}

/**
 * Handle document / diagram upload
 */
async function uploadFile(picker) {
  if (!picker.files || !picker.files[0]) return;
  const file = picker.files[0];
  const formData = new FormData();
  formData.append("file", file);
  formData.append("user_id", userId);

  appendMessage("bot", `⏳ Uploading and indexing <b>${file.name}</b>...`);
  try {
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      appendMessage("bot", `❌ Upload failed: ${data.detail || JSON.stringify(data)}`);
    } else {
      appendMessage("bot", `✅ <b>${data.filename}</b> successfully indexed into pgvector and Neo4j (${data.chunks_indexed} chunks)!`);
    }
  } catch (e) {
    appendMessage("bot", `❌ Upload failed: ${e}`);
  }
  picker.value = "";
}

// Initial conversations load
loadConversations();
