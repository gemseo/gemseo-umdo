// Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com
//
// This program is free software; you can redistribute it and/or
// modify it under the terms of the GNU Lesser General Public
// License version 3 as published by the Free Software Foundation.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public License
// along with this program; if not, write to the Free Software Foundation,
// Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.

// Open the external links in new tabs.
//
// external_links.css draws an "open in new tab" icon after these links.
// Screen readers do not announce this icon,
// so every link opening in a new tab also gets the visually hidden text
// "(opens in new tab)", including the links whose target is set in the pages,
// whether "_blank" or any other target opening a new tab or window;
// a link with an aria-labelledby also references this text in it,
// and a link with an aria-label, or without text but with a title,
// gets this text at the end of its aria-label instead.
//
// A link is internal when it points to the origin serving the page,
// so that localhost and the preview sites behave like the published site:
// navigation.instant makes the relative links absolute after each page swap,
// so they point to the origin serving the page.
// A link is also internal when it points to one of the internal hosts
// or to one of their subdomains.
// A link to an internal origin or host is still external
// when its path starts with one of the external paths,
// e.g. the redirect stubs pointing at documentations hosted elsewhere:
// the browser must then perform a real navigation and follow the redirect,
// instead of navigation.instant swapping the stub in
// as if it were a regular page of this site.
// Any other http(s) link is external.

(function () {
  // docs-tools prebuild replaces this line by the options of the project.
  const options = {"internalHosts": [], "externalPaths": []};

  // docs-tools prebuild lowercases the internal hosts, strips their leading dots
  // and rejects those with a port, a trailing dot
  // or an IPv4 address in another form than the canonical dotted-quad one,
  // so that they compare with url.hostname, lowercase, without port
  // and with the IPv4 addresses in canonical dotted-quad form;
  // url.hostname keeps the trailing dot of a fully qualified host name,
  // e.g. "gemseo.org." for "https://gemseo.org./doc/", so the caller strips it.
  function isInternalHost(host) {
    return options.internalHosts.some(
      (internalHost) => host === internalHost || host.endsWith("." + internalHost),
    );
  }

  // url.pathname is percent-encoded, e.g. "/doc%20%C3%A9/" for "/doc é/",
  // so the external paths are percent-encoded the same way to compare with it.
  // The URL parser keeps the existing escapes as written,
  // e.g. "%c3%a9" or "%7E" for "~",
  // so normalizePath upper-cases their hexadecimal digits
  // and decodes those of the characters that the URL parser keeps literal,
  // i.e. the unreserved characters and the characters !$&'()*+,;=:@,
  // e.g. "%28" for the "(" of "/doc(old)/",
  // both in the external paths and in the paths of the links;
  // "/", "%", "?" and "#" stay encoded, as decoding them would change the path.
  function normalizePath(pathname) {
    return pathname.replace(/%([0-9A-Fa-f]{2})/g, (escape, hex) => {
      const character = String.fromCharCode(parseInt(hex, 16));
      return /[A-Za-z0-9\-._~!$&'()*+,;=:@]/.test(character)
        ? character
        : "%" + hex.toUpperCase();
    });
  }

  // docs-tools prebuild rejects the paths read as a host or with dot segments,
  // but a path that still fails to parse is dropped
  // rather than stopping the script.
  // Only the pathname is kept and every path starts with "/",
  // so any base gives the same result: a fixed one is used,
  // as window.location.origin is "null" on a page with an opaque origin,
  // e.g. a file:// page in Firefox, and fails to parse as a base.
  const externalPathPrefixes = [];
  for (const path of options.externalPaths) {
    try {
      externalPathPrefixes.push(
        normalizePath(new URL(path, "https://docs-tools.invalid").pathname).replace(
          /\/+$/,
          "",
        ),
      );
    } catch {
      continue;
    }
  }

  function hasExternalPath(url) {
    const pathname = normalizePath(url.pathname);
    return externalPathPrefixes.some(
      (prefix) => pathname === prefix || pathname.startsWith(prefix + "/"),
    );
  }

  function isExternal(url) {
    if (url.protocol !== "http:" && url.protocol !== "https:") {
      return false;
    }
    if (
      url.origin === window.location.origin ||
      isInternalHost(url.hostname.replace(/\.$/, ""))
    ) {
      return hasExternalPath(url);
    }
    return true;
  }

  const hiddenTextClass = "docs-tools-visually-hidden";
  const newTabText = "(opens in new tab)";
  // The number of hidden texts referenced by an aria-labelledby,
  // to give each one a unique id.
  let newTabTextCount = 0;

  // A link opens in a new tab or window when it has a target
  // other than the empty one and the keywords _self, _parent and _top,
  // which are case-insensitive:
  // "_blank", but also "_new" or the name of a window.
  // external_links.css draws its icon after the links matching the same selector.
  const newTabLinkSelector =
    "a[target]:not([target='']):not([target='_self' i])" +
    ":not([target='_parent' i]):not([target='_top' i])";

  function announceNewTab(link) {
    // The script runs again after each page swap,
    // on the links of the header and the footer that kept their text.
    if (link.querySelector(":scope > ." + hiddenTextClass)) {
      return;
    }
    // The copy button of the code blocks copies their innerText,
    // which includes the visually hidden text,
    // so the links of the code blocks and the signatures do not get it,
    // nor the icon of external_links.css.
    if (link.closest("pre, code")) {
      return;
    }
    const text = document.createElement("span");
    text.className = hiddenTextClass;
    text.textContent = " " + newTabText;
    // An aria-labelledby takes precedence over the aria-label and the text
    // of the link as its accessible name,
    // so the hidden text is added to the elements it references.
    const labelledBy = link.getAttribute("aria-labelledby")?.trim();
    if (labelledBy) {
      text.id = "docs-tools-new-tab-" + ++newTabTextCount;
      link.setAttribute("aria-labelledby", labelledBy + " " + text.id);
      link.append(text);
      return;
    }
    // An aria-label replaces the text of the link as its accessible name,
    // and an icon-only link, e.g. a social link of the footer
    // or the button "Edit this page", is named after its title,
    // so the visually hidden text would be its whole accessible name:
    // the text is appended to the aria-label or to the title instead,
    // unless the aria-label already ends with it after a previous run.
    // A link without text but with an image with an alt text,
    // e.g. a badge or a logo, is named after this alt text, not its title,
    // so it gets the visually hidden text after its image.
    // A link of an inline SVG would not render an HTML text as text,
    // so its own text goes to its aria-label instead.
    const label =
      link.getAttribute("aria-label")?.trim() ||
      (link instanceof SVGElement ? link.textContent.trim() : "") ||
      (link.textContent.trim() || link.querySelector("img[alt]:not([alt=''])")
        ? ""
        : link.getAttribute("title")?.trim());
    if (label) {
      if (!label.endsWith(newTabText)) {
        link.setAttribute("aria-label", label + " " + newTabText);
      }
      return;
    }
    link.append(text);
  }

  function openExternalLinksInNewTabs() {
    // isExternal keeps only the http(s) links,
    // including the protocol-relative ones and those with an upper-case scheme.
    // The links of an inline SVG are matched too: their href, target and relList
    // are not the strings and the token list of the HTML links,
    // so the attributes are read and written instead.
    for (const link of document.querySelectorAll("a[href]")) {
      if (link.hasAttribute("target")) {
        continue;
      }
      let url;
      try {
        url = new URL(link.getAttribute("href"), document.baseURI);
      } catch {
        // An unparsable href, e.g. "http://", must not stop the other links.
        continue;
      }
      if (isExternal(url)) {
        link.setAttribute("target", "_blank");
        const rel = new Set(link.getAttribute("rel")?.split(/\s+/).filter(Boolean));
        rel.add("noopener").add("noreferrer");
        link.setAttribute("rel", [...rel].join(" "));
      }
    }
    for (const link of document.querySelectorAll(newTabLinkSelector)) {
      announceNewTab(link);
    }
  }

  if (typeof document$ !== "undefined") {
    // Run again after each page swap of navigation.instant.
    document$.subscribe(openExternalLinksInNewTabs);
  } else if (document.readyState !== "loading") {
    // A script loaded with async may run after DOMContentLoaded.
    openExternalLinksInNewTabs();
  } else {
    document.addEventListener("DOMContentLoaded", openExternalLinksInNewTabs);
  }
})();
