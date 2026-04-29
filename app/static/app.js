/**
 * Pair Explorer: auto-submit when the pair dropdown changes.
 */
document.addEventListener("DOMContentLoaded", () => {
  const sel = document.querySelector("select[data-autosubmit]");
  if (sel && sel.form) {
    sel.addEventListener("change", () => {
      sel.form.submit();
    });
  }
});
