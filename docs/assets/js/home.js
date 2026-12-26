/*
Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com

This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
International License. To view a copy of this license, visit
http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
Commons, PO Box 1866, Mountain View, CA 94042, USA.
*/

/*
Copied from the home page of the GEMSEO documentation
(gitlab.com/gemseo/dev/gemseo, docs/assets/js/home.js); keep it in sync.
The license header above is the one of this copy,
so it stays in a closed-source project too.
The differences are marked "Template:": the quick start card is wired even
without learning paths, its foot shows a button to the first tutorial,
a goal without pages links to the issue tracker of the project, if any,
the last goal is stored per site rather than for all the sites of the domain,
the Copy buttons also work outside a secure context,
give the focus back after such a copy
and tell the screen readers whether the copy worked,
the keyboard focus stays on the goal row or the collapse button
that rebuilt the panel,
the collapse button tells the screen readers whether the goal list is shown,
the resize observer measures in the next frame
and stops watching the panel off the home page,
and the class gh-js on <html> tells home.css that this script runs.

Documentation home orientation panel. Renders a master/detail learning-path
widget from the JSON produced at build time by the docs-tools prebuild.
Runs only on the home page (guarded by the presence of #gemseo-lp) and is
compatible with the mkdocs-material instant-navigation observable `document$`.

The data is normally read from the #gemseo-lp-data element that
overrides/partials/content.html embeds in the home page, which costs no request at all.
Fetching the three build assets one by one is kept as a fallback, for the case
where that element is missing.
Template: the fallback never runs here,
since content.html always embeds this element with #gemseo-lp;
it is kept to stay in sync with the GEMSEO copy.
*/

(function () {
  "use strict";

  var DATA_FILE = "assets/learning_paths.json";
  // Reading times computed before the build by the docs-tools prebuild, keyed
  // by page url. Pages that opt out (reading_time: false) are absent from it.
  var TIMES_FILE = "assets/reading_times.json";
  // Complexity levels computed before the build by the docs-tools prebuild, keyed
  // by page url. Pages that do not opt in (no valid `complexity` frontmatter)
  // are absent from it.
  var LEVELS_FILE = "assets/complexities.json";
  // The element holding the three above, embedded by overrides/partials/content.html.
  var DATA_ELEMENT_ID = "gemseo-lp-data";
  // Template: the id of the goal list, which the collapse button controls.
  var GOALS_ID = "gemseo-lp-goals";
  // Template: the projects share the domain gemseo.gitlab.io, hence the storage,
  // so the key ends with the path of the home page, the only page that uses it,
  // e.g. /dev/gemseo-pns/develop/.
  // It is read when the home page renders, not when this script loads:
  // with instant navigation, the script loads once on the first page of the visit,
  // which may be another page.
  function roleKey() {
    return "gemseo.lastRole:" + location.pathname.replace(/index\.html$/, "");
  }

  // Template: tell home.css that this script runs, so that it reserves the height
  // of the learning paths only when this script will fill them.
  document.documentElement.classList.add("gh-js");

  var TYPES = {
    explanation: { kicker: "Understand", label: "Explanation", dot: "oklch(0.6 0.13 300)" },
    tutorial: { kicker: "Learn", label: "Tutorial", dot: "oklch(0.58 0.12 155)" },
    howto: { kicker: "Do", label: "How-to", dot: "oklch(0.58 0.14 256)" },
    reference: { kicker: "Look up", label: "Reference", dot: "oklch(0.66 0.12 65)" },
  };
  var TYPE_ORDER = ["explanation", "tutorial", "howto", "reference"];
  // Above this many resources, any group's list -- explanation, tutorial, how-to
  // or reference alike -- becomes a bounded scroll region
  // (`.gh-group__items--capped` in home.css) so that one long list, such as the
  // eight explanations of the `optimize` goal, does not push the whole home page
  // down.
  var SCROLL_ROWS = 5;
  var LEVEL_NAME = { beginner: "Beginner", intermediate: "Intermediate", advanced: "Advanced" };

  var cache = null; // parsed JSON, reused across instant-navigation loads
  var times = {}; // page url -> minutes, reused across instant-navigation loads
  var levels = {}; // page url -> complexity level, reused across instant-nav

  // Normalise a resource path or page url to a shared key (no surrounding
  // slashes) so both sides of the lookup match.
  function timeKey(path) {
    return String(path).replace(/^\/+/, "").replace(/\/+$/, "");
  }

  // Re-key a `page url -> value` map by the normalised path so lookups match
  // regardless of trailing slashes (page urls keep them, resource paths may not).
  function normKeys(map) {
    var normalised = {};
    Object.keys(map || {}).forEach(function (key) {
      normalised[timeKey(key)] = map[key];
    });
    return normalised;
  }

  // Reading-time label for a resource, or null when none should be shown.
  // Reference resources keep a static "Reference" label; how-to and tutorial
  // never show a time; explanation resources show the computed time when their
  // target page opted in (reading_time: true), and nothing otherwise.
  function readTime(resource) {
    if (resource.type === "reference") return "Reference";
    if (resource.type === "howto" || resource.type === "tutorial") return null;
    var minutes = times[timeKey(resource.path)];
    if (minutes == null) return null;
    return minutes + " min read";
  }

  // Complexity label for a resource, or null when none should be shown. How-to
  // and tutorial resources never show one (their targets are gallery-generated
  // pages with no frontmatter); every other resource shows the level only when
  // its target page opted in via `complexity:` frontmatter.
  function complexity(resource) {
    if (resource.type === "howto" || resource.type === "tutorial") return null;
    var level = levels[timeKey(resource.path)];
    if (level == null) return null;
    return LEVEL_NAME[level] || null;
  }

  // Small DOM helper. `props.text` sets textContent (safe); everything else is
  // an attribute. `children` is an array of nodes.
  function el(tag, props, children) {
    var node = document.createElement(tag);
    props = props || {};
    Object.keys(props).forEach(function (key) {
      if (key === "text") node.textContent = props[key];
      else if (key === "class") node.className = props[key];
      else node.setAttribute(key, props[key]);
    });
    (children || []).forEach(function (child) {
      if (child) node.appendChild(child);
    });
    return node;
  }

  function isExternal(path) {
    return /^https?:\/\//i.test(path);
  }

  // Turn a resource/prereq path into anchor attributes.
  function linkAttrs(path) {
    if (isExternal(path)) return { href: path, target: "_blank", rel: "noopener" };
    return { href: path };
  }

  function onActivate(node, handler) {
    node.addEventListener("click", handler);
    node.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        handler(event);
      }
    });
  }

  // ---------- rendering ----------

  function renderRole(state, role) {
    var active = role.id === state.selRole;
    var row = el("div", {
      class: "gh-role" + (active ? " gh-role--active" : ""),
      role: "button",
      tabindex: "0",
      title: role.title,
      "aria-pressed": active ? "true" : "false",
      "data-goal": role.id,
    });
    row.appendChild(el("span", { class: "gh-badge", text: role.code }));
    var textWrap = el("span", { class: "gh-role__text" }, [
      el("span", { class: "gh-role__title", text: role.title }),
      el("span", { class: "gh-role__blurb", text: role.blurb }),
    ]);
    row.appendChild(textWrap);
    onActivate(row, function () {
      if (state.selRole === role.id) return;
      state.selRole = role.id;
      try {
        localStorage.setItem(roleKey(), role.id);
      } catch (e) {}
      render(state);
      // Template: render() replaced the row, so focus its new copy,
      // or the keyboard focus would fall back to the top of the page.
      var rows = state.root.querySelectorAll(".gh-role[data-goal]");
      for (var i = 0; i < rows.length; i++) {
        if (rows[i].getAttribute("data-goal") === role.id) {
          rows[i].focus();
          break;
        }
      }
    });
    return row;
  }

  function renderPrereqs(role) {
    var list = role.prerequisites || [];
    if (!list.length) return null;
    var chips = el("div", { class: "gh-prereq__chips" });
    list.forEach(function (pr) {
      var attrs = linkAttrs(pr.path);
      attrs.class = "gh-chip";
      var chip = el("a", attrs, [document.createTextNode(pr.title)]);
      chips.appendChild(chip);
    });
    return el("div", { class: "gh-prereq" }, [
      el("span", { class: "gh-prereq__label", text: "Prerequisites" }),
      chips,
    ]);
  }

  function renderResource(resource) {
    var attrs = linkAttrs(resource.path);
    attrs.class = "gh-res";
    var level = complexity(resource);
    var line = el("span", { class: "gh-res__line" }, [
      el("span", { class: "gh-res__title", text: resource.title }),
      level ? el("span", { class: "gh-res__level", text: level }) : null,
    ]);
    var label = readTime(resource);
    var body = el("span", { class: "gh-res__body" }, [
      line,
      el("span", { class: "gh-res__desc", text: resource.desc }),
      label ? el("span", { class: "gh-res__time", text: label }) : null,
    ]);
    return el("a", attrs, [body]);
  }

  function renderGroups(role) {
    var groups = TYPE_ORDER.map(function (type) {
      var items = (role.resources || []).filter(function (r) {
        return r.type === type;
      });
      return { type: type, items: items };
    }).filter(function (g) {
      return g.items.length > 0;
    });

    if (!groups.length) {
      var hint = el("span", { class: "gh-empty__hint" });
      // Template: the issue tracker of the project, which docs/index.md gives
      // when the project is open source or named gemseo-<name>,
      // in place of the one of GEMSEO.
      var home = document.querySelector(".gemseo-home[data-issues]");
      var issues = home ? home.getAttribute("data-issues") : "";
      if (issues) {
        hint.appendChild(document.createTextNode("Browse the full documentation from the tabs above, or "));
        hint.appendChild(el("a", { href: issues, target: "_blank", rel: "noopener", text: "open an issue" }));
        hint.appendChild(document.createTextNode(" to request one."));
      } else {
        hint.appendChild(document.createTextNode("Browse the full documentation from the tabs above."));
      }
      return el("div", { class: "gh-empty" }, [
        el("span", { class: "gh-empty__title", text: "No curated pages for this goal yet." }),
        hint,
      ]);
    }

    var grid = el("div", { class: "gh-groups" });
    groups.forEach(function (group) {
      var meta = TYPES[group.type];
      var head = el("div", { class: "gh-group__head" }, [
        el("span", { class: "gh-group__dot", style: "background:" + meta.dot }),
        el("span", { class: "gh-group__kicker", text: meta.kicker }),
        el("span", { class: "gh-group__label", text: "· " + meta.label }),
      ]);
      var itemProps = { class: "gh-group__items" };
      if (group.items.length > SCROLL_ROWS) {
        itemProps.class += " gh-group__items--capped";
        // Read back by `markOverflow()` once the list is in the document.
        itemProps["data-count"] = String(group.items.length);
        itemProps["data-label"] = meta.label;
      }
      var items = el("div", itemProps);
      group.items.forEach(function (resource) {
        items.appendChild(renderResource(resource));
      });
      grid.appendChild(el("div", { class: "gh-group" }, [head, items]));
    });
    return grid;
  }

  /*
  A capped list only *usually* overflows: whether the row past the cap is really
  cut depends on the column width, since a wrapped description makes the rows
  taller. So the decorations -- the fade, the scrollbar gutter, the total count
  and the keyboard tab stop -- are driven by a measurement rather than by the
  item count, and a capped list that ends up fitting gets none of them.
  `overflow-y: auto` already hides the scrollbar on its own in that case.

  Must run with the list in the document: `scrollHeight` and `clientHeight` are
  both 0 on a detached node.
  */
  function markOverflow(root) {
    var lists = root.querySelectorAll(".gh-group__items--capped");
    Array.prototype.forEach.call(lists, function (list) {
      var over = list.scrollHeight > list.clientHeight + 1; // 1px of rounding slack
      list.classList.toggle("gh-group__items--overflowing", over);
      if (over) {
        // Without a tab stop the rows past the cut cannot be reached by keyboard
        // alone, and without a label a screen reader announces a bare group.
        list.setAttribute("tabindex", "0");
        list.setAttribute("role", "group");
        list.setAttribute(
          "aria-label",
          list.getAttribute("data-label") +
            ": " +
            list.getAttribute("data-count") +
            " pages, scrollable list"
        );
      } else {
        list.removeAttribute("tabindex");
        list.removeAttribute("role");
        list.removeAttribute("aria-label");
      }
      // The count is what the cut row cannot give: how many rows there are in all.
      var head = list.parentNode.querySelector(".gh-group__head");
      var badge = head.querySelector(".gh-group__count");
      if (over && !badge) {
        head.appendChild(
          el("span", { class: "gh-group__count", text: list.getAttribute("data-count") })
        );
      } else if (!over && badge) {
        head.removeChild(badge);
      }
    });
  }

  /*
  Re-measure when the detail pane is resized. `render()` already re-runs on a goal
  switch and on the goal-list collapse, so this only covers a viewport resize or a
  zoom. Absent on old browsers, in which case the measurement simply stays the one
  taken at render time.
  Template: the measurement waits for the next frame, at most one at a time:
  measured in the callback, a list that starts or stops overflowing
  changes the size of the observed pane in the same frame,
  and the browser logs a ResizeObserver loop error.
  */
  var overflowFrame = 0;
  var overflowObserver =
    typeof ResizeObserver === "function"
      ? new ResizeObserver(function () {
          if (overflowFrame) return;
          overflowFrame = requestAnimationFrame(function () {
            overflowFrame = 0;
            var root = document.getElementById("gemseo-lp");
            if (root) markOverflow(root);
          });
        })
      : null;

  function render(state) {
    var root = state.root;
    var goals = state.data.goals;
    var selected =
      goals.filter(function (g) {
        return g.id === state.selRole;
      })[0] || goals[0];
    state.selRole = selected.id;

    root.textContent = "";

    // Section header.
    root.appendChild(
      el("div", { class: "gh-lp__head" }, [el("h2", { text: "What do you want to do?" })])
    );

    // Master column.
    var collapseBtn = el("button", {
      class: "gh-icon-btn",
      type: "button",
      "aria-label": state.sidebarOpen ? "Collapse goal list" : "Show goal list",
      title: state.sidebarOpen ? "Collapse goal list" : "Show goal list",
      text: state.sidebarOpen ? "‹" : "›",
      // Template: tell the screen readers whether the goal list is shown.
      "aria-expanded": state.sidebarOpen ? "true" : "false",
      "aria-controls": GOALS_ID,
      "data-gh-collapse": "",
    });
    collapseBtn.addEventListener("click", function () {
      state.sidebarOpen = !state.sidebarOpen;
      render(state);
      // Template: render() replaced the button, so focus its new copy,
      // or the keyboard focus would fall back to the top of the page.
      var button = state.root.querySelector("[data-gh-collapse]");
      if (button) button.focus();
    });

    var masterHead = el("div", { class: "gh-master__head" });
    if (state.sidebarOpen) {
      masterHead.appendChild(el("span", { class: "gh-master__title", text: "Goals" }));
    }
    masterHead.appendChild(collapseBtn);

    var masterList = el("div", { class: "gh-master__list", id: GOALS_ID });
    goals.forEach(function (role) {
      masterList.appendChild(renderRole(state, role));
    });
    var master = el("div", { class: "gh-master" }, [masterHead, masterList]);

    // Detail column.
    var detailHead = el("div", { class: "gh-detail__head" });
    detailHead.appendChild(el("span", { class: "gh-detail__code", text: selected.code }));
    detailHead.appendChild(
      el("div", { style: "min-width:0" }, [
        el("div", { class: "gh-detail__title", text: selected.title }),
        el("div", { class: "gh-detail__blurb", text: selected.blurb }),
        selected.audience
          ? el("div", { class: "gh-detail__audience", text: "For: " + selected.audience })
          : null,
      ])
    );

    var detail = el("div", { class: "gh-detail" }, [detailHead]);
    var prereqs = renderPrereqs(selected);
    if (prereqs) detail.appendChild(prereqs);
    detail.appendChild(renderGroups(selected));

    root.appendChild(
      el("div", { class: "gh-grid" + (state.sidebarOpen ? "" : " gh-grid--collapsed") }, [master, detail])
    );

    markOverflow(root);
    if (overflowObserver) {
      // `render()` rebuilds the DOM, so the previous target is gone: drop it
      // rather than stacking one observation per render.
      overflowObserver.disconnect();
      overflowObserver.observe(detail);
    }
  }

  // ---------- boot ----------

  // Template: the first page of the gallery of tutorials, read from the
  // navigation rendered in the page (hidden on the home page, but present),
  // which lists the gallery index first and then the tutorials in the gallery
  // order; null when the project has no gallery of tutorials or an empty one.
  var TUTORIALS = "generated/examples/tutorials/";

  function firstTutorial() {
    var links = document.querySelectorAll(".md-nav--primary a.md-nav__link[href]");
    for (var i = 0; i < links.length; i++) {
      var path = new URL(links[i].href).pathname;
      var at = path.indexOf(TUTORIALS);
      if (at !== -1 && path.length > at + TUTORIALS.length) {
        return links[i].href;
      }
    }
    return null;
  }

  function wireQuickStart() {
    var card = document.querySelector(".gemseo-home .gh-card");
    if (!card || card.dataset.wired) return;
    card.dataset.wired = "1";

    // Template: show the button to the first tutorial when there is one,
    // and the card foot, hidden when it has no other button.
    var button = card.querySelector(".gh-card__tutorial");
    var tutorial = firstTutorial();
    if (button && tutorial) {
      button.href = tutorial;
      button.hidden = false;
      button.parentElement.hidden = false;
    }

    // Top tabs: Install / Verify / First run each reveal one fixed-height panel.
    var qtabs = card.querySelectorAll(".gh-qtab");
    var panels = card.querySelectorAll(".gh-panel");
    qtabs.forEach(function (qtab) {
      qtab.addEventListener("click", function () {
        var target = qtab.getAttribute("data-panel");
        qtabs.forEach(function (other) {
          var active = other === qtab;
          other.classList.toggle("gh-qtab--active", active);
          other.setAttribute("aria-selected", active ? "true" : "false");
        });
        panels.forEach(function (panel) {
          var active = panel.getAttribute("data-panel") === target;
          panel.classList.toggle("gh-panel--active", active);
          if (active) {
            panel.removeAttribute("hidden");
          } else {
            panel.setAttribute("hidden", "");
          }
        });
      });
    });

    // Template: the live region that showCopied fills, added before any copy:
    // a screen reader may miss a region added with its message.
    card.appendChild(
      el("span", { class: "gh-copy-status gh-visually-hidden", role: "status", "aria-live": "polite" })
    );

    // Copy buttons: every button carries its own `data-copy` payload (install
    // command, verify command, first-run snippet). One handler serves all.
    card.querySelectorAll(".gh-cmd__copy").forEach(function (button) {
      button.addEventListener("click", function () {
        var payload = button.getAttribute("data-copy") || "";
        if (!payload) return;
        // Template: navigator.clipboard exists only in a secure context,
        // e.g. not on docs served over plain http.
        if (!navigator.clipboard) {
          showCopied(button, copyWithTextarea(payload));
          return;
        }
        navigator.clipboard.writeText(payload).then(
          function () {
            showCopied(button, true);
          },
          function () {
            showCopied(button, copyWithTextarea(payload));
          }
        );
      });
    });
  }

  // Template: copy the text with a hidden textarea and the legacy copy command,
  // for the browsers without navigator.clipboard; return whether it worked.
  // The focus goes back to the element that had it, e.g. the Copy button,
  // so that the next Tab does not restart at the top of the page.
  function copyWithTextarea(text) {
    var area = el("textarea", {
      readonly: "",
      "aria-hidden": "true",
      style: "position:fixed;top:0;left:0;opacity:0;pointer-events:none",
    });
    area.value = text;
    var focused = document.activeElement;
    document.body.appendChild(area);
    area.select();
    var copied = false;
    try {
      copied = document.execCommand("copy");
    } catch (e) {}
    document.body.removeChild(area);
    if (focused && typeof focused.focus === "function") focused.focus();
    return copied;
  }

  // Template: tell on the button whether the copy worked, for a moment,
  // and tell the screen readers in a polite live region,
  // since the aria-label of the button hides its text from them.
  function showCopied(button, copied) {
    var message = copied ? "Copied ✓" : "Copy failed";
    button.textContent = message;
    var status = button.closest(".gh-card").querySelector(".gh-copy-status");
    if (status) {
      // Emptied first, so that the same message is announced again.
      status.textContent = "";
      setTimeout(function () {
        status.textContent = copied ? "Copied" : "Copy failed";
      }, 50);
    }
    clearTimeout(button._ct);
    button._ct = setTimeout(function () {
      button.textContent = "Copy";
    }, 1500);
  }

  function initialRole(goals) {
    try {
      var last = localStorage.getItem(roleKey());
      if (last && goals.some(function (g) { return g.id === last; })) {
        return last;
      }
    } catch (e) {}
    return goals[0].id;
  }

  function mount(root, data) {
    wireQuickStart();

    if (!data.goals || !data.goals.length) {
      // Template: without goals, remove the section rather than leave it empty.
      var section = root.closest(".gh-lp");
      if (section) section.hidden = true;
      return;
    }
    var state = {
      root: root,
      data: data,
      selRole: initialRole(data.goals),
      sidebarOpen: true,
    };
    render(state);
  }

  // Render from the data embedded in the page by overrides/partials/content.html, when
  // present. Returns true when the panel has been rendered, false when the
  // caller should fall back to fetching the three build assets.
  function readInline(root) {
    var node = document.getElementById(DATA_ELEMENT_ID);
    if (!node) return false;

    var payload;
    try {
      payload = JSON.parse(node.textContent);
    } catch (e) {
      return false;
    }
    if (!payload || !payload.goals) return false;

    times = normKeys(payload.times);
    levels = normKeys(payload.levels);
    cache = { goals: payload.goals };
    mount(root, cache);
    return true;
  }

  function boot() {
    // Template: the home page has the quick start card without learning paths.
    wireQuickStart();
    var root = document.getElementById("gemseo-lp");
    if (!root) {
      // Not the home page: nothing to render.
      // Template: with instant navigation, the panel of the home page left behind
      // is detached but still observed, so release it.
      if (overflowObserver) overflowObserver.disconnect();
      return;
    }
    if (root.dataset.ready === "1") return;
    root.dataset.ready = "1";

    if (cache) {
      mount(root, cache);
      return;
    }
    if (readInline(root)) {
      return;
    }
    // Template: never reached, see the header of this file.
    // Reading times are best-effort: if the file is missing, times stay empty
    // and the listing simply shows no "min read" labels.
    fetch(new URL(TIMES_FILE, document.baseURI).href)
      .then(function (response) {
        return response.ok ? response.json() : {};
      })
      .catch(function () {
        return {};
      })
      .then(function (data) {
        times = normKeys(data);
        // Complexity levels are best-effort too: a missing file leaves levels
        // empty and no complexity tag is shown.
        return fetch(new URL(LEVELS_FILE, document.baseURI).href);
      })
      .then(function (response) {
        return response.ok ? response.json() : {};
      })
      .catch(function () {
        return {};
      })
      .then(function (data) {
        levels = normKeys(data);
        return fetch(new URL(DATA_FILE, document.baseURI).href);
      })
      .then(function (response) {
        if (!response.ok) throw new Error("HTTP " + response.status);
        return response.json();
      })
      .then(function (data) {
        cache = data;
        mount(root, data);
      })
      .catch(function (error) {
        root.dataset.ready = "";
        root.appendChild(
          el("p", { class: "gh-lp__hint", text: "Could not load the learning paths (" + error.message + ")." })
        );
      });
  }

  if (typeof window.document$ !== "undefined" && window.document$.subscribe) {
    window.document$.subscribe(function () {
      boot();
    });
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
