/**
 * Dynamic Follow-up Recommendation Cards Component (Beautiful UI Pattern)
 * Displays clickable prompt pills that automatically execute the next question.
 */

class FollowupsComponent {
  /**
   * Render follow-up pills HTML
   */
  static render(questions) {
    if (!questions || !Array.isArray(questions) || questions.length === 0) {
      return "";
    }

    const pills = questions.map((q) => {
      const escaped = q.replace(/'/g, "\\'").replace(/"/g, "&quot;");
      return `
        <button class="followup-pill" type="button" onclick="window.sendFollowupQuery('${escaped}')">
          <span>💡</span>
          <span>${q}</span>
        </button>
      `;
    }).join("");

    return `
      <div class="followups-container">
        <div class="followups-header">
          <span>💡 Suggested Next Steps:</span>
        </div>
        <div class="followups-list">
          ${pills}
        </div>
      </div>
    `;
  }
}

window.FollowupsComponent = FollowupsComponent;
