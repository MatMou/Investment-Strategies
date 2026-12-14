// Render math written by pandoc (--katex) and reveal "Open in Colab" links on GitHub Pages.
(function () {
  function renderMath() {
    if (!window.katex) return;
    document.querySelectorAll("span.math").forEach(function (el) {
      var display = el.classList.contains("display");
      var tex = el.textContent.replace(/^\\[\(\[]|\\[\)\]]$/g, "");
      try {
        window.katex.render(tex, el, { displayMode: display, throwOnError: false, macros: Object.assign({}, window.KATEX_MACROS || {}) });
      } catch (e) { /* leave the TeX source visible */ }
    });
  }

  function colabLinks() {
    var host = window.location.hostname;
    if (!/\.github\.io$/.test(host)) return;
    var user = host.split(".")[0];
    var first = window.location.pathname.split("/").filter(Boolean)[0] || "";
    var siteDirs = ["weeks", "notebooks", "materials", "index.html", "syllabus.html", "assets", "downloads"];
    var repo = siteDirs.indexOf(first) === -1 && first ? first : host;
    document.querySelectorAll("[data-colab]").forEach(function (li) {
      var a = li.querySelector("a");
      a.href = "https://colab.research.google.com/github/" + user + "/" + repo + "/blob/main/" + li.getAttribute("data-colab");
      a.target = "_blank";
      a.rel = "noopener";
      li.hidden = false;
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    renderMath();
    colabLinks();
  });
})();
