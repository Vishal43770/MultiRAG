/**
 * Enterprise Thinking Process Component
 * Renders the top bar (Thinking Pill + Copy/Raw actions) and collapsible timeline inside an Assistant Card.
 */

class ThinkingComponent {
  constructor() {
    this.cardEl = null;
    this.topBarEl = null;
    this.pillBtn = null;
    this.statusDotWrap = null;
    this.titleEl = null;
    this.accordionEl = null;
    this.listEl = null;
    this.startTime = Date.now();
    this.stepCount = 0;
    this.isDone = false;
  }

  /**
   * Mount top bar and timeline inside the given assistant card element
   */
  mount(cardEl) {
    this.startTime = Date.now();
    this.cardEl = cardEl;

    const topBar = document.createElement("div");
    topBar.className = "card-top-bar";
    topBar.innerHTML = `
      <button type="button" class="thinking-pill" aria-expanded="true">
        <span class="status-dot-wrap" style="color: var(--accent-blue);">
          <svg class="spin-loader" width="12" height="12" viewBox="0 0 24 24" fill="none">
            <circle opacity="0.22" cx="12" cy="12" r="9" stroke="currentColor" stroke-width="3"></circle>
            <path fill="currentColor" d="M12 3a9 9 0 0 1 9 9h-3a6 6 0 0 0-6-6V3z"></path>
          </svg>
        </span>
        <span class="thinking-pill-text shimmer-text">Analyzing &amp; retrieving context...</span>
        <svg class="chevron-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="6 9 12 15 18 9"></polyline>
        </svg>
      </button>

      <div class="top-action-group" role="group" aria-label="Quick actions">
        <button type="button" class="top-action-btn js-copy-btn" title="Copy response">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
            <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
          </svg>
        </button>
        <button type="button" class="top-action-btn js-raw-btn" title="Toggle Raw JSON / Markdown payload" aria-pressed="false">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <polyline points="16 18 22 12 16 6"></polyline>
            <polyline points="8 6 2 12 8 18"></polyline>
          </svg>
        </button>
      </div>
    `;

    const accordion = document.createElement("div");
    accordion.className = "accordion-wrap is-open js-thinking-accordion";
    accordion.innerHTML = `
      <div class="accordion-inner">
        <div class="timeline-box">
          <ol class="timeline-list"></ol>
        </div>
      </div>
    `;

    cardEl.appendChild(topBar);
    cardEl.appendChild(accordion);

    this.topBarEl = topBar;
    this.pillBtn = topBar.querySelector(".thinking-pill");
    this.statusDotWrap = topBar.querySelector(".status-dot-wrap");
    this.titleEl = topBar.querySelector(".thinking-pill-text");
    this.accordionEl = accordion;
    this.listEl = accordion.querySelector(".timeline-list");

    this.pillBtn.addEventListener("click", () => {
      const open = this.pillBtn.getAttribute("aria-expanded") === "true";
      this.pillBtn.setAttribute("aria-expanded", String(!open));
      this.accordionEl.classList.toggle("is-open", !open);
    });

    return this;
  }

  /**
   * Add a live step to the vertical timeline
   */
  addStep(step) {
    if (!this.listEl) return;
    this.stepCount++;
    const stepElapsed = ((Date.now() - this.startTime) / 1000).toFixed(2) + "s";

    const li = document.createElement("li");
    li.className = "timeline-step";
    li.setAttribute("data-state", "done");
    li.innerHTML = `
      <span class="step-node">
        <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="20 6 9 17 4 12"></polyline>
        </svg>
      </span>
      <div class="step-info">
        <div class="step-title">${this._escape(step.title || "")}</div>
        ${step.details ? `<div class="step-detail">${this._escape(step.details)}</div>` : ""}
      </div>
      <span class="step-duration">${stepElapsed}</span>
    `;

    this.listEl.appendChild(li);
  }

  /**
   * Finalize thinking state: swap spinner for emerald dot & show total time + step count
   */
  finish() {
    if (this.isDone) return;
    this.isDone = true;

    const elapsed = ((Date.now() - this.startTime) / 1000).toFixed(1);
    if (this.titleEl) {
      this.titleEl.classList.remove("shimmer-text");
      this.titleEl.textContent = `Thought for ${elapsed}s · ${this.stepCount} ${this.stepCount === 1 ? "step" : "steps"}`;
    }
    if (this.statusDotWrap) {
      this.statusDotWrap.style.color = "";
      this.statusDotWrap.innerHTML = `<span class="status-dot"></span>`;
    }
  }

  /**
   * Collapse the thinking timeline smoothly after the response completes
   */
  collapse() {
    if (this.pillBtn) {
      this.pillBtn.setAttribute("aria-expanded", "false");
    }
    if (this.accordionEl) {
      this.accordionEl.classList.remove("is-open");
    }
  }

  _escape(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
}

window.ThinkingComponent = ThinkingComponent;
