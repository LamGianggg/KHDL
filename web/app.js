// Client-side UI helpers cho Streamlit parent DOM
(function () {
    const doc = window.parent.document;
    const container = doc.querySelector('[data-testid="stAppViewContainer"]');
    if (container) {
        container.scrollTo({ top: 0, behavior: "smooth" });
    }
})();
