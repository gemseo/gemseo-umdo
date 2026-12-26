---
title: "gemseo-umdo"
hide:
  - navigation
  - toc
---

<!--
Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com

This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
International License. To view a copy of this license, visit
http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
Commons, PO Box 1866, Mountain View, CA 94042, USA.
-->
<!--
The theme adds a title when the page has no h1:
this one is there for the screen readers only,
the hero shows the name.
-->
<h1 class="gh-visually-hidden">gemseo-umdo</h1>

<!--
The styles are in assets/css/home.css,
the buttons are wired by assets/js/home.js.
Learning paths appear under this content
once the directory docs/learning_paths describes them,
see the README of docs-tools (gitlab.com/gemseo/dev/doc/docs-tools).
A goal without pages links to the issue tracker given by data-issues.
-->

<div class="gemseo-home" data-issues="https://gitlab.com/gemseo/dev/gemseo-umdo/-/issues">

<section class="gh-intro">
  <div class="gh-hero">
    <div class="gh-hero-logo" style="--gh-chars: 4">
      <img src="assets/images/gemseo/gemseo_logo_transparent.svg" alt="gemseo" />
      <span class="suffix">umdo</span>
    </div>
    <p class="gh-intro__text">Robust MDO and advanced UQ with GEMSEO.</p>
    <p class="gh-intro__text">Browse this documentation from the tabs above.
    gemseo-umdo is a plugin of GEMSEO:
    you will find GEMSEO and its other plugins on <a href="https://gemseo.org" target="_blank" rel="noopener">gemseo.org</a>.</p>
    <div class="gh-intro__btns">
      <a class="gh-intro__btn" href="changelog/">Changelog</a>
    </div>
  </div>
  <div class="gh-card">
    <div class="gh-card__head">
      <span class="gh-card__title">Quick start</span>
    </div>
    <div class="gh-panels">
      <div class="gh-cmds">
        <div class="gh-cmd">
          <span class="gh-cmd__label">uv</span>
          <span class="gh-cmd__prompt">$</span>
          <span class="gh-cmd__text">uv pip install gemseo-umdo</span>
          <button type="button" class="gh-cmd__copy" aria-label="Copy the uv install command" data-copy="uv pip install gemseo-umdo">Copy</button>
        </div>
        <div class="gh-cmd">
          <span class="gh-cmd__label">pip</span>
          <span class="gh-cmd__prompt">$</span>
          <span class="gh-cmd__text">pip install gemseo-umdo</span>
          <button type="button" class="gh-cmd__copy" aria-label="Copy the pip install command" data-copy="pip install gemseo-umdo">Copy</button>
        </div>
      </div>
    </div>
    <!--
    The button to the first tutorial is shown by assets/js/home.js,
    which points it to the first tutorial when there is one.
    -->
    <div class="gh-card__foot">
      <a class="gh-card__tutorial" href="generated/examples/tutorials/" hidden>First tutorial</a>
      <a href="https://gemseo.org/doc/gemseo" target="_blank" rel="noopener">GEMSEO documentation</a>
    </div>
  </div>
</section>

</div>
