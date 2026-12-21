// "Ask Claude": a chat with Claude in the page, with the reader's own Anthropic API key, shared by the report and the
// index (report.py and index.py put this file and chat.css into each page), as chunkmirage's code panel does. Deep
// Chat (deepchat.dev) draws the conversation; the conversation itself runs here, with Anthropic's SDK: a question
// goes to Claude with the page's tools, Claude asks for what it needs (find problems, show one), the page answers
// from its own data, and so on until Claude replies. Both load from jsDelivr the first time the panel opens.
// The conversation as the reader saw it, and the key, go from page to page in the tab (CHAT_CARRY, the tab's session
// storage, for an hour), so a question asked on the index continues in the report it opened, key and all. The key goes
// nowhere else but to Anthropic. Session storage is per tab and per site, and Fileglancer serves everyone's files from
// one site, so another Fileglancer page opened in this tab could read it, as it could get the key from the browser's
// password manager if the reader saved it there (the key box is a sign-in form, the key as the password, so a browser
// can offer to): the reader's choice, with a spending limit on the key (getting started: Ask Claude). "change" removes
// the key from the tab.
const CHAT_LIBS = {
  deepChat: "https://cdn.jsdelivr.net/npm/deep-chat@2.5.1/dist/deepChat.bundle.js",
  sdk: "https://cdn.jsdelivr.net/npm/@anthropic-ai/sdk@0.131.0/+esm",
};
const CHAT_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"];
const CHAT_STEPS = 12;  // tool rounds per question at most
const CHAT_CARRY = "liconn-err-chat";  // session storage: {at, from, model, turns, key?}
const CHAT_CARRY_MS = 3600e3;  // a conversation (and key) not touched for this long is not carried on
const CHAT_PLACE = "liconn-err-chat-place";  // local storage: where the reader dragged the panel, and its size


// `system`: what Claude is told once (stable, so it is cached); `tools`: the page's tools (Anthropic's format);
// `run(name, input)`: one tool's result, as an object (thrown errors go back to Claude as errors); `context()`: what
// is on screen now, added to each question; `intro`, `placeholder`: the chat's texts; `done()`: after each reply;
// `ours(url)`: whether a page is one of this page's own (its reports, its index), which a link in the chat opens with
// the conversation and the key.
function makeChat(button, {root = document.body, system, tools, run, context = () => "", intro, placeholder, done = () => {},
  ours = () => false}) {
  let panel = null, client = null, key = "", controller = null, loading = null, picked = "";
  let takeKey = () => false;  // the key from the box, if one is in it (set once the panel is built)
  const messages = [];  // the whole conversation, as sent (thinking and tool blocks included), append-only
  const turns = [];  // as the reader saw it, {role: "user" | "ai", text}: what goes on to the next page
  const SDK = {};
  // The key goes into storage only as this page is left (`withKey`), and the next page takes it out again as it
  // loads: while a page is open the key is in its memory alone, not where another page of this origin could read it.
  const carry = (withKey = false) => {
    try {
      sessionStorage.setItem(CHAT_CARRY, JSON.stringify({at: Date.now(), from: document.title, model: picked, turns,
        ...(withKey && key ? {key} : {})}));
    } catch (e) { /* no storage: each page starts afresh */ }
  };
  // What the page before, in this tab, left: the conversation, its turns as plain text (that page's tool steps stay
  // there; the panel opens with it), and the key.
  let carried = null;
  try {
    const c = JSON.parse(sessionStorage.getItem(CHAT_CARRY) || "null");
    if (c && Array.isArray(c.turns) && Date.now() - c.at < CHAT_CARRY_MS) carried = c;
    if (c && (c.key || !carried)) {  // taken: the key, and a conversation too old to carry on
      if (carried) sessionStorage.setItem(CHAT_CARRY, JSON.stringify({...c, key: undefined}));
      else sessionStorage.removeItem(CHAT_CARRY);
    }
  } catch (e) { /* none */ }
  if (carried) {
    key = typeof carried.key === "string" ? carried.key : "";
    picked = typeof carried.model === "string" ? carried.model : "";
    turns.push(...carried.turns.filter(t => t && (t.role === "user" || t.role === "ai") && typeof t.text === "string"));
    turns.forEach((t, i) => messages.push({role: t.role === "ai" ? "assistant" : "user",
      content: i === 0 ? `(Earlier, on another page, ${carried.from}:)\n${t.text}` : t.text}));
  }
  addEventListener("pagehide", () => carry(true));  // on to the next page in this tab

  const open = () => {
    if (!panel) build();
    panel.hidden = false;
    if (!loading) loading = load();  // again after a failed load
    (key && panel.querySelector("deep-chat") || panel.querySelector(".chat-key")).focus();
  };
  const build = () => {
    panel = document.createElement("section");
    panel.className = "chat-panel";
    panel.setAttribute("aria-label", "Ask Claude");
    panel.innerHTML = `<div class="chat-head"><b>Ask Claude</b><span class="chat-status" aria-live="polite"></span>` +
      `<button type="button" class="chat-new" title="start a new conversation">new</button>` +
      `<button type="button" class="chat-min" aria-label="minimize" title="minimize: just this bar (again to restore)">–</button>` +
      `<button type="button" class="chat-close" aria-label="close">×</button></div>` +
      // A sign-in form, the key as its password (a password box: hidden from screenshots, screen readers and
      // assistants reading the page) and a fixed name, so the browser's offer to save it labels it.
      `<div class="chat-setup"><form class="chat-key-form" autocomplete="on">` +
      `<input class="chat-user" type="text" name="username" autocomplete="username" value="Anthropic API key" tabindex="-1" aria-hidden="true">` +
      `<input class="chat-key" type="password" name="password" autocomplete="current-password" spellcheck="false" ` +
      `placeholder="Anthropic API key" title="Your own key, kept in this tab and sent only to Anthropic" aria-label="Anthropic API key">` +
      `<button type="submit" class="chat-use">use</button></form>` +
      `<div class="chat-key-in" hidden>Key in · <button type="button" class="chat-change">change</button></div>` +
      `<input class="chat-model" list="chat-models" spellcheck="false" placeholder="${CHAT_MODELS[0]}" ` +
      `title="The model: pick one from the list, or type another" aria-label="model">` +
      `<datalist id="chat-models">${CHAT_MODELS.map(m => `<option value="${m}">`).join("")}</datalist>` +
      `<div class="chat-note">The page keeps the key in this tab (as you move between these pages, for an hour; ` +
      `change removes it) and sends it only to Anthropic; your browser may offer to save it. Questions and ` +
      `what Claude looks up on this page go to Anthropic too. A key comes from ` +
      `<a href="https://console.anthropic.com/settings/keys" target="_blank" rel="noopener">console.anthropic.com</a>.</div></div>` +
      `<div class="chat-box"><p class="chat-loading">Loading the chat…</p></div>` +
      `<div class="chat-grip" title="drag to resize" aria-hidden="true"></div>`;
    root.append(panel);
    // Keys typed here stay here: the page's own (n and p step through flagged ranges) would take them, as the input
    // inside Deep Chat's shadow DOM reaches the page as the <deep-chat> element, not as a text box.
    for (const type of ["keydown", "keyup", "keypress"]) panel.addEventListener(type, ev => {
      ev.stopPropagation();
      if (type === "keydown" && ev.key === "Escape") { panel.hidden = true; button.focus(); }
    });
    place();
    panel.querySelector(".chat-close").addEventListener("click", () => { panel.hidden = true; button.focus(); });
    panel.querySelector(".chat-min").addEventListener("click", () => panel.classList.toggle("minimized"));
    panel.querySelector(".chat-new").addEventListener("click", () => {
      if (controller) controller.abort();
      messages.length = 0;
      turns.length = 0;
      try { sessionStorage.removeItem(CHAT_CARRY); } catch (e) { /* none */ }
      const chat = panel.querySelector("deep-chat");
      if (chat && chat.clearMessages) chat.clearMessages();
    });
    const form = panel.querySelector(".chat-key-form"), keyBox = form.querySelector(".chat-key");
    const keyIn = panel.querySelector(".chat-key-in"), modelBox = panel.querySelector(".chat-model");
    modelBox.value = picked;
    const shown = () => { form.hidden = !!key; keyIn.hidden = !key; };
    // The key from the box, on "use" or Enter (a sign-in, which the browser may offer to save), or when a question is
    // asked with one in it (a key the browser filled in). The form then gives way to "Key in", and the box is emptied
    // a moment later, once the browser has taken what it would save.
    takeKey = () => {
      const v = keyBox.value.trim();
      if (!v) return false;
      key = v;
      client = null;
      shown();
      setTimeout(() => { keyBox.value = ""; }, 3000);
      return true;
    };
    form.addEventListener("submit", ev => { ev.preventDefault(); takeKey(); });
    panel.querySelector(".chat-change").addEventListener("click", () => { key = ""; client = null; carry(); shown(); keyBox.focus(); });
    shown();
    modelBox.addEventListener("input", () => { picked = modelBox.value.trim(); });
  };
  // Dragged by its title bar and resized from its corner grip, kept where the reader left it, in the window.
  const place = () => {
    let at = null;
    try { at = JSON.parse(localStorage.getItem(CHAT_PLACE) || "null"); } catch (e) { /* none */ }
    if (at && at.w && at.h) Object.assign(panel.style, {width: `${at.w}px`, height: `${at.h}px`});
    if (at && Number.isFinite(at.x) && Number.isFinite(at.y)) moveTo(at.x, at.y);
    const head = panel.querySelector(".chat-head");
    head.addEventListener("pointerdown", ev => {
      if (ev.button !== 0 || ev.target.closest("button")) return;
      const r = panel.getBoundingClientRect(), dx = ev.clientX - r.left, dy = ev.clientY - r.top;
      const frames = [...document.querySelectorAll("iframe")];  // the viewer would take the pointer as it passes over
      frames.forEach(f => { f.style.pointerEvents = "none"; });
      try { head.setPointerCapture(ev.pointerId); } catch (e) { /* a pointer the browser no longer tracks */ }
      const move = e => moveTo(e.clientX - dx, e.clientY - dy);
      const up = () => {
        head.removeEventListener("pointermove", move);
        head.removeEventListener("pointerup", up);
        frames.forEach(f => { f.style.pointerEvents = ""; });
        remember();
      };
      head.addEventListener("pointermove", move);
      head.addEventListener("pointerup", up);
      ev.preventDefault();
    });
    // Resized from the grip at its lower right corner, which follows the pointer (the panel is pinned by its upper left
    // corner first: pinned to the window's corner, a size change would move it instead).
    const grip = panel.querySelector(".chat-grip");
    grip.addEventListener("pointerdown", ev => {
      if (ev.button !== 0) return;
      const r = panel.getBoundingClientRect();
      moveTo(r.left, r.top);
      const frames = [...document.querySelectorAll("iframe")];
      frames.forEach(f => { f.style.pointerEvents = "none"; });
      try { grip.setPointerCapture(ev.pointerId); } catch (e) { /* a pointer the browser no longer tracks */ }
      const move = e => Object.assign(panel.style, {
        width: `${Math.max(300, Math.min(innerWidth - r.left - 4, e.clientX - r.left))}px`,
        height: `${Math.max(280, Math.min(innerHeight - r.top - 4, e.clientY - r.top))}px`});
      const up = () => {
        grip.removeEventListener("pointermove", move);
        grip.removeEventListener("pointerup", up);
        frames.forEach(f => { f.style.pointerEvents = ""; });
        remember();
      };
      grip.addEventListener("pointermove", move);
      grip.addEventListener("pointerup", up);
      ev.preventDefault();
    });
  };
  const moveTo = (x, y) => {
    const w = panel.offsetWidth || 440;
    Object.assign(panel.style, {left: `${Math.min(Math.max(0, x), Math.max(0, innerWidth - w))}px`,
      top: `${Math.min(Math.max(0, y), Math.max(0, innerHeight - 48))}px`, right: "auto", bottom: "auto"});
  };
  const remember = () => {
    if (panel.hidden || panel.classList.contains("minimized")) return;
    const r = panel.getBoundingClientRect(), moved = panel.style.left !== "";
    try {
      localStorage.setItem(CHAT_PLACE, JSON.stringify({w: Math.round(r.width), h: Math.round(r.height),
        ...(moved ? {x: Math.round(r.left), y: Math.round(r.top)} : {})}));
    } catch (e) { /* no storage: it opens at the corner */ }
  };
  const status = text => { if (panel) panel.querySelector(".chat-status").textContent = text; };
  const model = () => panel.querySelector(".chat-model").value.trim() || CHAT_MODELS[0];

  const load = async () => {
    try {
      const [{default: Anthropic}] = await Promise.all([import(CHAT_LIBS.sdk), import(CHAT_LIBS.deepChat)]);
      SDK.Anthropic = Anthropic;
    } catch (e) {
      panel.querySelector(".chat-box").innerHTML = '<p class="chat-loading">The chat could not load (it comes from ' +
        "cdn.jsdelivr.net): check the network, then close and reopen this panel.</p>";
      loading = null;
      return;
    }
    const chat = document.createElement("deep-chat");
    Object.assign(chat, {
      introMessage: {text: intro},
      ...(turns.length ? {history: turns.map(t => ({role: t.role, text: t.text}))} : {}),
      textInput: {placeholder: {text: placeholder}, styles: {container: {backgroundColor: "var(--page)", border: "1px solid var(--rule)", color: "var(--text-primary)"}}},
      remarkable: {linkTarget: "_self"},  // a #problem=3 link moves this page; other links: the click handler below
      chatStyle: {width: "100%", height: "100%", backgroundColor: "var(--surface-1)", border: "none", fontSize: "13px", fontFamily: "inherit"},
      messageStyles: {default: {
        shared: {bubble: {maxWidth: "94%", padding: "6px 10px", lineHeight: "1.45"}},
        ai: {bubble: {backgroundColor: "var(--surface-2, var(--page))", color: "var(--text-primary)"}},
        user: {bubble: {backgroundColor: "var(--link)", color: "var(--page)"}},
      }, intro: {bubble: {backgroundColor: "var(--surface-2, var(--page))", color: "var(--text-secondary)"}},
      error: {bubble: {backgroundColor: "rgba(230,103,103,0.15)", color: "var(--text-primary)"}}},
      auxiliaryStyle: "a { color: var(--link); } p { margin: 0.3em 0; } ul, ol { margin: 0.3em 0; padding-left: 1.3em; }",
      connect: {handler: async (body, signals) => {
        signals.stopClicked.listener = () => controller && controller.abort();
        const question = (body.messages || []).map(m => m.text).filter(Boolean).at(-1) || "";
        if (!key) takeKey();
        if (!key) return signals.onResponse({error: "Paste your Anthropic API key above first: it stays in this tab, for this visit."});
        turns.push({role: "user", text: question});
        try {
          const answer = safeLinks(await ask(question));
          turns.push({role: "ai", text: answer});
          signals.onResponse({text: answer});
        } catch (e) {
          signals.onResponse({error: errorText(e)});
        } finally {
          status("");
          carry();
          done();
        }
      }},
    });
    // A link in an answer: a place in this page moves it; one of this page's own pages takes the conversation and
    // the key along; any other page opens in a new tab, so the report stays and the key does not leave with it.
    chat.addEventListener("click", ev => {
      const a = ev.composedPath().find(n => n.tagName === "A" && n.href);
      if (!a) return;
      const url = new URL(a.href, location.href);
      if (url.origin === location.origin && url.pathname === location.pathname) return;
      ev.preventDefault();
      if (url.origin === location.origin && ours(url)) handOff(url.href);
      else window.open(url.href, "_blank", "noopener");
    });
    panel.querySelector(".chat-box").replaceChildren(chat);
  };

  // One question: to Claude with the tools, each tool use answered from the page, until Claude replies.
  const ask = async question => {
    client = client || new SDK.Anthropic({apiKey: key, dangerouslyAllowBrowser: true});
    const now = context();
    messages.push({role: "user", content: now ? `<on_screen>\n${now}\n</on_screen>\n\n${question}` : question});
    controller = new AbortController();
    for (let step = 0; step < CHAT_STEPS; step++) {
      const m = model();
      status(step ? "Claude is looking…" : "Claude is thinking…");
      const params = {
        model: m, max_tokens: 16000, messages, tools,
        system: [{type: "text", text: system, cache_control: {type: "ephemeral"}}],  // tools and system: cached
        cache_control: {type: "ephemeral"},  // and the conversation so far
        output_config: {effort: "medium"},
      };
      // A request Claude declines is re-run on the model Anthropic picks (Haiku has no fallback).
      if (!m.includes("haiku")) Object.assign(params, {betas: ["server-side-fallback-2026-07-01"], fallbacks: "default"});
      const reply = await client.beta.messages.create(params, {signal: controller.signal});
      messages.push({role: "assistant", content: reply.content});
      const text = reply.content.filter(b => b.type === "text").map(b => b.text).join("\n\n").trim();
      if (reply.stop_reason === "refusal") return (text ? text + "\n\n" : "") + "_Claude declined to answer this._";
      if (reply.stop_reason === "pause_turn") continue;
      const uses = reply.content.filter(b => b.type === "tool_use");
      if (reply.stop_reason !== "tool_use" || !uses.length) {
        return (text || "_No answer._") + (reply.stop_reason === "max_tokens" ? "\n\n_(cut off: too long)_" : "");
      }
      const results = [];
      for (const use of uses) {
        status(`Claude is looking: ${use.name.replace(/_/g, " ")}`);
        try {
          results.push({type: "tool_result", tool_use_id: use.id, content: JSON.stringify(await run(use.name, use.input || {}))});
        } catch (e) {
          results.push({type: "tool_result", tool_use_id: use.id, is_error: true, content: String((e && e.message) || e)});
        }
      }
      messages.push({role: "user", content: results});  // every result of a step in one message
    }
    return `_Stopped after ${CHAT_STEPS} lookups without an answer: ask again, more narrowly._`;
  };

  const errorText = e => {
    const A = SDK.Anthropic || {};
    if (e && e.name === "AbortError" || A.APIUserAbortError && e instanceof A.APIUserAbortError) return "Stopped.";
    if (A.AuthenticationError && e instanceof A.AuthenticationError) return "Anthropic refused the key: check it at console.anthropic.com (API keys).";
    if (A.PermissionDeniedError && e instanceof A.PermissionDeniedError) return "This key may not use that model: pick another.";
    if (A.NotFoundError && e instanceof A.NotFoundError) return `No model called ${model()}: pick one from the list.`;
    if (A.RateLimitError && e instanceof A.RateLimitError) return "Too many requests for this key just now: wait a minute and ask again.";
    if (A.APIConnectionError && e instanceof A.APIConnectionError) return "Could not reach Anthropic: check the network.";
    if (A.APIError && e instanceof A.APIError) return `Anthropic answered with an error${e.status ? ` (${e.status})` : ""}: ${e.message}`;
    return String((e && e.message) || e);
  };
  // Links Claude writes: places in this page (#problem=3), pages beside it (relative: the index's reports) and https
  // pages; anything else (javascript:, data:, //elsewhere) becomes plain text.
  const safeLinks = text => text.replace(/\[([^\]]*)\]\(([^)\s]*)\)/g, (all, label, url) =>
    (/^(#|https:\/\/)/.test(url) || (!/^[a-z][a-z0-9+.-]*:/i.test(url) && !url.startsWith("//")) ? all : label));

  // Go to `url` (one of this page's reports or the index), with the conversation and the key.
  const handOff = url => { carry(true); location.href = url; };
  button.addEventListener("click", () => (panel && !panel.hidden ? (panel.hidden = true) : open()));
  if (turns.length) open();
  return {open, handOff};
}

// Across analyses: the index's data (index.py: index_data) as three tools, on the index and in every report: list
// the analyses, find problems across them (ranked as within a report), and open a report at a problem, once Claude
// has replied (`take()` in `done`: the page hands off to it). `analyses()` gives the data, or a promise of it (a
// report fetches the index the first time it is asked); `prefix` turns the index's links, relative to the index,
// into this page's; `find` names the search (a report has its own find_problems). `run` returns undefined for a
// tool that is not one of these. On the index, `filters()` says which of the page's filters are on, in words ("" for
// none), and `shown(analysis, problem)` whether the page shows a problem under them: the search then keeps to what the
// page shows unless Claude asks for everything. `index`, in a report: the index's address, for open_index ("take me
// back").
function indexTools(analyses, {prefix = "", find = "find_problems", filters = null, shown = null, index = null} = {}) {
  const lc = x => String(x ?? "").toLowerCase();
  const here = link => (link && !/^([a-z][a-z0-9+.-]*:|\/|#)/i.test(link) ? prefix + link : link);
  const analysisOf = (all, q) => all.find(a => lc(a.analysis) === lc(q)) ||
    all.find(a => lc(`${a.analysis} ${a.date} ${a.variant} ${a.level}`).includes(lc(q)));
  let opening = null;  // a report to open once Claude has replied
  const tools = [
    {name: "list_analyses", description: "Every analysis on the index: dataset, date, level, stacks, problems, how " +
      "many major, imaging errors, flagged ranges, how well its stacks' overlaps line up.",
     input_schema: {type: "object", additionalProperties: false, properties: {}}},
    {name: find, description: "Problems across every analysis (or one), worst first, ranked as within a report, " +
      "each with its link into its report. Every filter is optional.",
     input_schema: {type: "object", additionalProperties: false, properties: {
       analysis: {type: "string", description: "a dataset's name, e.g. sample_A, Mouse-A"},
       kind: {type: "string", description: "e.g. blur, seam, spacing jump"},
       how_bad: {type: "string", enum: ["major", "minor", "faint", "can't judge", "none"]},
       cause: {type: "string", description: "the cause check's result, e.g. imaging error, neighbours have it too, not an error"},
       ...(shown ? {ignore_page_filters: {type: "boolean", description: "true: search every problem, also those the " +
         "page's filters hide. Otherwise, while filters are on, only the problems the page shows are searched."}} : {}),
       limit: {type: "integer", description: "default 15, at most 60"}}}},
    {name: "open_report", description: "Open an analysis's report in this tab once you have replied, at one of its " +
      "problems (its worst slice, first or last) or at its start. The conversation goes with it.",
     input_schema: {type: "object", additionalProperties: false, required: ["analysis"], properties: {
       analysis: {type: "string"}, problem: {type: "integer", description: "3 for P3"},
       at: {type: "string", enum: ["first", "worst", "last"]}}}},
    ...(index ? [{name: "open_index", description: "Go back to the index (the page that lists every analysis) in this " +
      "tab once you have replied. The conversation goes with it.",
      input_schema: {type: "object", additionalProperties: false, properties: {}}}] : []),
  ];
  const run = async (name, q) => {
    if (!tools.some(t => t.name === name)) return undefined;
    if (name === "open_index") { opening = index; return {opens_after_your_reply: "the index"}; }
    const all = await analyses();
    const on = shown && filters ? filters() : "";  // the page's filters, in words, when any is on
    if (name === "list_analyses") return all.map(({worst, ...a}) => ({...a, report: here(a.report),
      ...(on ? {problems_shown_on_page: worst.filter(p => shown(a, p)).length} : {})}));
    if (name === find) {
      const one = q.analysis ? analysisOf(all, q.analysis) : null;
      if (q.analysis && !one) throw new Error(`no analysis like ${q.analysis}: list_analyses has them`);
      const every = (one ? [one] : all).flatMap(a => a.worst.map(p => ({a, p})));
      const kept = on && !q.ignore_page_filters ? every.filter(({a, p}) => shown(a, p)) : every;
      const found = kept.map(({a, p}) => ({analysis: a.analysis, ...p, link: here(p.link)}))
        .filter(p => (!q.kind || lc(p.what).includes(lc(q.kind))) && (!q.how_bad || lc(p.how_bad).startsWith(lc(q.how_bad))) &&
          (!q.cause || lc(p.cause).includes(lc(q.cause))));
      const cmp = (x, y) => { for (let i = 0; i < x.rank.length; i++) if (x.rank[i] !== y.rank[i]) return x.rank[i] < y.rank[i] ? -1 : 1; return 0; };
      found.sort(cmp);
      const n = Math.max(1, Math.min(60, Number.isFinite(q.limit) ? q.limit : 15));
      return {matching: found.length, problems: found.slice(0, n).map(({rank, on_page, ...p}) => p),
        ...(kept !== every ? {page_filters: on, hidden_by_page_filters: every.length - kept.length} : {})};
    }
    const a = analysisOf(all, q.analysis);
    if (!a || !a.report) throw new Error(`no report for ${q.analysis}`);
    if (q.problem !== undefined && (q.problem < 1 || q.problem > a.problems)) throw new Error(`${a.analysis} has P1 to P${a.problems}`);
    opening = here(a.report) + (q.problem ? `#problem=${q.problem}${q.at && q.at !== "worst" ? `&at=${q.at}` : ""}` : "");
    return {opens_after_your_reply: opening};
  };
  const take = () => { const url = opening; opening = null; return url; };
  return {tools, run, take};
}
