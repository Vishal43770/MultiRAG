/**
 * Enterprise Sources & Evidence Drawer Component
 * Renders the stacked-icon "N sources" pill and expandable evidence drawer.
 */

class ContextCardsComponent {
  static _escape(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  static _badgeMeta(index) {
    const palette = [
      {
        color: "emerald",
        icon: `<svg width="9" height="9" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline></svg>`,
      },
      {
        color: "blue",
        icon: `<svg width="9" height="9" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"></ellipse><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"></path><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"></path></svg>`,
      },
      {
        color: "amber",
        icon: `<svg width="9" height="9" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path></svg>`,
      },
    ];
    return palette[index % palette.length];
  }

  /**
   * Render the stacked-icon "N sources" button HTML
   */
  static renderPill(sources) {
    if (!sources || sources.length === 0) return "";
    const badgeCount = Math.min(3, sources.length);
    let badgesHtml = "";
    for (let i = 0; i < badgeCount; i++) {
      const m = ContextCardsComponent._badgeMeta(i);
      badgesHtml += `<span class="mini-badge ${m.color}">${m.icon}</span>`;
    }
    const label = sources.length === 1 ? "1 source" : `${sources.length} sources`;
    return `
      <button type="button" class="sources-pill js-sources-toggle" aria-expanded="false">
        <span class="stacked-badges" aria-hidden="true">${badgesHtml}</span>
        <span>${label}</span>
      </button>
    `;
  }

  /**
   * Render the expandable Sources & Evidence Drawer HTML
   */
  static renderDrawer(sources, images) {
    if ((!sources || sources.length === 0) && (!images || images.length === 0)) {
      return "";
    }

    let cardsHtml = "";
    if (sources && sources.length > 0) {
      cardsHtml = sources
        .map((src, idx) => {
          const m = ContextCardsComponent._badgeMeta(idx);
          const scorePct = Math.round((src.score || 0) * 100);
          const pagePart = src.page_number !== null && src.page_number !== undefined ? `Page ${src.page_number}` : "Section";
          const methodPart = src.method ? src.method.toUpperCase() : "HYBRID";
          const snippet = ContextCardsComponent._escape(src.text || "");
          const sourceName = ContextCardsComponent._escape(src.source || "Document");

          return `
            <div class="source-card" data-source-index="${idx}">
              <button type="button" class="source-card-trigger" aria-expanded="false" onclick="const c=this.closest('.source-card'); const ex=c.classList.toggle('is-expanded'); this.setAttribute('aria-expanded', String(ex));">
                <div class="source-card-left">
                  <span class="source-file-badge ${m.color}">${m.icon}</span>
                  <div class="source-meta">
                    <div class="source-filename">${sourceName}</div>
                    <div class="source-sub">${pagePart} &middot; ${methodPart}</div>
                  </div>
                </div>
                <div class="source-card-right">
                  <span class="match-badge">${scorePct}% Match</span>
                  <svg class="chevron-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <polyline points="6 9 12 15 18 9"></polyline>
                  </svg>
                </div>
              </button>
              <div class="source-snippet-wrap">
                <div class="source-snippet-inner">
                  <div class="source-snippet-body">${snippet}</div>
                </div>
              </div>
            </div>
          `;
        })
        .join("");
    }

    let imagesHtml = "";
    if (images && images.length > 0) {
      imagesHtml = `
        <div style="display:flex;flex-wrap:wrap;gap:10px;margin-top:8px;">
          ${images
            .map(
              (url) =>
                `<img src="${ContextCardsComponent._escape(url)}" alt="Retrieved Visual" style="max-height:180px;border-radius:8px;border:1px solid var(--border-subtle);" />`
            )
            .join("")}
        </div>
      `;
    }

    const totalCount = sources ? sources.length : 0;
    return `
      <div class="sources-drawer-wrap js-sources-drawer">
        <div class="sources-drawer-inner">
          <div class="sources-drawer">
            <div class="drawer-header">
              <span class="drawer-badge">
                <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <circle cx="11" cy="11" r="8"></circle>
                  <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
                </svg>
                <span>Tri-Hybrid Evidence &middot; ${totalCount} ${totalCount === 1 ? "chunk" : "chunks"}</span>
              </span>
              <button type="button" class="drawer-close-btn js-drawer-close" aria-label="Close sources drawer">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <line x1="18" y1="6" x2="6" y2="18"></line>
                  <line x1="6" y1="6" x2="18" y2="18"></line>
                </svg>
              </button>
            </div>
            <div class="source-cards-list">${cardsHtml}</div>
            ${imagesHtml}
          </div>
        </div>
      </div>
    `;
  }
}

window.ContextCardsComponent = ContextCardsComponent;
