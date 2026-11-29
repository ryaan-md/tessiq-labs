/* The scroll driver.
 *
 * One stage pinned to the viewport, a column of beats scrolling over it, and a
 * single number -- how far the copy has got, in beats -- that the viewer turns
 * into camera angle, lighting and what is revealed. Everything here is
 * read-only observation of the scroll position: no scroll hijacking, no
 * smooth-scroll override, and the wheel keeps doing exactly what the reader
 * expects.
 *
 * Cost control: the scroll listener is passive and does nothing but store a
 * flag; all work happens once per animation frame, and only when the progress
 * actually changed. If the reader asked for reduced motion the driver is never
 * attached at all -- the viewer draws one composed still instead.
 */

const Scrolly = (() => {
  const EPS = 0.0015;            /* ignore sub-pixel scroll noise */

  /**
   * Progress measured in beats rather than in pixels: 0 while the first beat
   * is centred in the viewport (or has not reached the centre yet), 1 when the
   * second is, and so on, linear in between. Keying the choreography to the
   * copy rather than to the section's length means it lands on the same
   * moments whatever height the beats wrap to -- phone, laptop or a 4K frame.
   *
   * @param {NodeList|Array} beats the beats, in document order
   * @param {Function} onProgress  called with 0..beats.length-1, at most once per frame
   */
  function trackBeats(beats, onProgress) {
    const list = Array.from(beats);
    if (!list.length) return;
    let queued = false;
    let last = -1;

    function measure() {
      queued = false;
      const mid = window.innerHeight / 2;
      const centres = list.map((b) => {
        const r = b.getBoundingClientRect();
        return r.top + r.height / 2;
      });
      let p = list.length - 1;
      if (mid <= centres[0]) {
        p = 0;
      } else {
        for (let i = 0; i < centres.length - 1; i++) {
          if (mid < centres[i + 1]) {
            const span = centres[i + 1] - centres[i];
            p = i + (span > 1 ? (mid - centres[i]) / span : 0);
            break;
          }
        }
      }
      if (Math.abs(p - last) < EPS) return;
      last = p;
      onProgress(p);
    }

    function schedule() {
      if (queued) return;
      queued = true;
      requestAnimationFrame(measure);
    }

    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule, { passive: true });
    schedule();
  }

  /**
   * Mark `targetEl` with `className` while `sectionEl` is under the top edge
   * of the viewport. The header uses it to go transparent over the hero.
   */
  function flagWhileOver(sectionEl, targetEl, className) {
    if (!sectionEl || !targetEl || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver((entries) => {
      targetEl.classList.toggle(className, entries[entries.length - 1].isIntersecting);
    }, { rootMargin: "0px 0px -96% 0px", threshold: 0 });
    io.observe(sectionEl);
  }

  /**
   * Dim every beat except the one crossing the middle of the viewport, so the
   * reader's eye is never asked to hold three blocks of copy at once. Purely
   * presentational: the text stays in the DOM, selectable and searchable.
   */
  function focusBeats(beats) {
    const list = Array.from(beats);
    if (!list.length || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) {
          list.forEach((b) => b.setAttribute("data-dim", b === e.target ? "0" : "1"));
        }
      });
    }, { rootMargin: "-46% 0px -46% 0px", threshold: 0 });
    list.forEach((b) => io.observe(b));
  }

  /**
   * Mark the nav link for the section currently in view. aria-current is the
   * whole mechanism: the styling hangs off it, so assistive tech and sighted
   * readers get the same signal.
   */
  function spy(navEl, sections) {
    if (!navEl || typeof IntersectionObserver === "undefined") return;
    const links = new Map();
    Array.from(navEl.querySelectorAll("a[href^='#']")).forEach((a) => {
      links.set(a.getAttribute("href").slice(1), a);
    });
    const visible = new Set();
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) visible.add(e.target.id);
        else visible.delete(e.target.id);
      });
      /* The topmost visible section wins, so the marker never flickers between
       * two sections that share the viewport. */
      let current = null;
      sections.forEach((s) => { if (!current && visible.has(s.id)) current = s.id; });
      links.forEach((a, id) => {
        if (id === current) a.setAttribute("aria-current", "true");
        else a.removeAttribute("aria-current");
      });
    }, { rootMargin: "-12% 0px -70% 0px", threshold: 0 });
    sections.forEach((s) => io.observe(s));
  }

  return { trackBeats, flagWhileOver, focusBeats, spy };
})();

window.Scrolly = Scrolly;
