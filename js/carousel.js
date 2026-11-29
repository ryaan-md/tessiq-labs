/* The pipeline as a carousel the scroll flicks through.
 *
 * The stages are one <ol> in index.html and stay one <ol>. This file pins it
 * to the viewport for a stretch of the page, lays the slides out in a row and
 * turns "how far the reader has scrolled through that stretch" into "which
 * stage is in the middle of the frame". Like the hero's driver in scrolly.js
 * it only ever reads the scroll position: the wheel, the keyboard and the
 * scrollbar keep doing exactly what the reader expects, and scrolling back
 * runs the stages in reverse.
 *
 * It is an enhancement and takes itself off again. With reduced motion, on a
 * narrow or short screen, or without script, the list is the static sequence
 * the stylesheet already draws -- so nothing below is needed to read the page.
 *
 * One stage of travel is one "step": an empty, in-flow marker as tall as the
 * distance the reader scrolls to move one slide on. Step i is centred in the
 * viewport exactly when slide i is centred in the frame, so "scroll to this
 * stage" is an ordinary scroll to an ordinary element -- which is what the
 * rail's buttons do, and what a capture script can do by selector. A step
 * carries its slide's .key-choice mark for that reason.
 */

const PipelineCarousel = (() => {
  const WIDE = "(min-width: 700px) and (min-height: 560px)";
  const STILL = "(prefers-reduced-motion: reduce)";
  const EASE = 0.2;              /* how fast the frame catches up with the scroll */
  const DWELL = 2.4;             /* > 1 holds each slide in the middle for longer */

  /** Hold on each stage, then flick to the next: i + a steep curve between. */
  function shaped(p) {
    const i = Math.round(p);
    const d = p - i;
    return i + Math.sign(d) * Math.pow(Math.abs(d) * 2, DWELL) / 2;
  }

  function init(root) {
    if (!root || !window.matchMedia) return;
    const pin = root.querySelector(".carousel-pin");
    const track = root.querySelector(".flow");
    const rail = root.querySelector(".carousel-rail");
    const count = root.querySelector(".carousel-count");
    if (!pin || !track) return;
    const slides = Array.from(track.children);
    const n = slides.length;
    if (n < 2) return;

    const wide = window.matchMedia(WIDE);
    const still = window.matchMedia(STILL);
    const two = (v) => String(v).padStart(2, "0");

    let on = false;
    let steps = null;
    let buttons = [];
    let centres = [];            /* each slide's centre, in the track's own pixels */
    let frame = 0;               /* width of the pinned frame */
    let pos = 0;                 /* where the frame is, in slides */
    let active = -1;
    let queued = false;

    function measure() {
      frame = pin.clientWidth;
      centres = slides.map((s) => s.offsetLeft + s.offsetWidth / 2);
    }

    /** Scroll progress through the pinned stretch, in slides: 0 .. n-1. */
    function progress() {
      const travel = root.offsetHeight - pin.offsetHeight;
      if (travel <= 0) return 0;
      const p = (-root.getBoundingClientRect().top / travel) * (n - 1);
      return Math.max(0, Math.min(n - 1, p));
    }

    function draw() {
      const i = Math.min(n - 2, Math.floor(pos));
      const x = centres[i] + (pos - i) * (centres[i + 1] - centres[i]);
      track.style.transform = `translate3d(${(frame / 2 - x).toFixed(2)}px,0,0)`;
      slides.forEach((s, k) => {
        s.style.setProperty("--d", Math.min(1, Math.abs(k - pos)).toFixed(3));
      });
      const now = Math.round(pos);
      if (now === active) return;
      active = now;
      slides.forEach((s, k) => s.classList.toggle("is-active", k === now));
      buttons.forEach((b, k) => {
        if (k === now) b.setAttribute("aria-current", "step");
        else b.removeAttribute("aria-current");
      });
      if (count) count.textContent = `${two(now + 1)} / ${two(n)}`;
    }

    function tick() {
      queued = false;
      if (!on) return;
      const target = shaped(progress());
      const gap = target - pos;
      pos = Math.abs(gap) < 0.001 ? target : pos + gap * EASE;
      draw();
      if (pos !== target) schedule();
    }

    function schedule() {
      if (queued || !on) return;
      queued = true;
      requestAnimationFrame(tick);
    }

    function relayout() {
      if (!on) return;
      measure();
      pos = shaped(progress());      /* a resize is not something to animate */
      draw();
    }

    function goTo(i) {
      const r = steps.children[i].getBoundingClientRect();
      window.scrollTo(0, r.top + window.scrollY + r.height / 2 - window.innerHeight / 2);
    }

    function enable() {
      on = true;
      root.style.setProperty("--n", String(n));
      root.classList.add("is-carousel");

      steps = document.createElement("div");
      steps.className = "carousel-steps";
      steps.setAttribute("aria-hidden", "true");
      slides.forEach((s) => {
        const step = document.createElement("span");
        step.className = s.classList.contains("key-choice") ? "carousel-step key-choice" : "carousel-step";
        steps.appendChild(step);
      });
      root.insertBefore(steps, pin);

      if (rail) {
        buttons = slides.map((s, i) => {
          const b = document.createElement("button");
          const title = s.querySelector("h3");
          b.type = "button";
          b.className = s.classList.contains("key-choice") ? "rail-stop key-choice" : "rail-stop";
          b.textContent = two(i + 1);
          b.setAttribute("aria-label", `Stage ${i + 1} of ${n}${title ? `: ${title.textContent.trim()}` : ""}`);
          b.addEventListener("click", () => goTo(i));
          rail.appendChild(b);
          return b;
        });
      }

      window.addEventListener("scroll", schedule, { passive: true });
      window.addEventListener("resize", relayout, { passive: true });
      active = -1;
      relayout();
      /* the display faces change the slides' widths when they arrive */
      if (document.fonts && document.fonts.ready) document.fonts.ready.then(relayout);
    }

    function disable() {
      on = false;
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", relayout);
      root.classList.remove("is-carousel");
      root.style.removeProperty("--n");
      if (steps) steps.remove();
      steps = null;
      buttons.forEach((b) => b.remove());
      buttons = [];
      track.style.transform = "";
      slides.forEach((s) => {
        s.style.removeProperty("--d");
        s.classList.remove("is-active");
      });
      if (count) count.textContent = "";
    }

    function decide() {
      const want = wide.matches && !still.matches;
      if (want === on) return;
      if (want) enable();
      else disable();
    }

    [wide, still].forEach((q) => {
      if (q.addEventListener) q.addEventListener("change", decide);
      else if (q.addListener) q.addListener(decide);
    });
    decide();
  }

  return { init };
})();

window.PipelineCarousel = PipelineCarousel;
