/**
 * Dynamic Tool Chips Component (Beautiful UI Pattern)
 * Displays active engines fired during tri-hybrid search (pgvector, BM25, Neo4j, Chit-Chat).
 */

class ToolChipsComponent {
  /**
   * Render dynamic tool chips into HTML string
   */
  static render(chipsData) {
    if (!chipsData || !Array.isArray(chipsData) || chipsData.length === 0) {
      return "";
    }

    const chipsHtml = chipsData.map((chip) => {
      let icon = "⚙️";
      let variantClass = "tool-chip-vector";

      if (chip.type === "vector") {
        icon = "⚡";
        variantClass = "tool-chip-vector";
      } else if (chip.type === "keyword" || chip.type === "bm25") {
        icon = "🔍";
        variantClass = "tool-chip-keyword";
      } else if (chip.type === "graph" || chip.type === "neo4j") {
        icon = "🕸️";
        variantClass = "tool-chip-graph";
      } else if (chip.type === "intent") {
        icon = "💬";
        variantClass = "tool-chip-intent";
      }

      return `
        <div class="tool-chip ${variantClass}">
          <span>${icon}</span>
          <span>${chip.label}</span>
          ${chip.count ? `<span style="opacity:0.8;font-size:0.68rem;">(${chip.count})</span>` : ""}
        </div>
      `;
    }).join("");

    return `<div class="tool-chips-container">${chipsHtml}</div>`;
  }
}

window.ToolChipsComponent = ToolChipsComponent;
