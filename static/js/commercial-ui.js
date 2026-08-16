(() => {
  const body = document.body;
  body.classList.add('js-enabled');
  const sidebar = document.querySelector('#workspace-sidebar');
  const sidebarToggle = document.querySelector('[data-sidebar-toggle]');
  const sidebarClosers = document.querySelectorAll('[data-sidebar-close]');
  const workspaceFrame = document.querySelector('.workspace-frame');
  const publicToggle = document.querySelector('[data-nav-toggle]');
  const publicNavigation = document.querySelector('#public-navigation');
  const workspaceMedia = window.matchMedia('(max-width: 900px)');
  let lastFocused = null;

  document.querySelector('.workspace-nav__item.active')?.setAttribute('aria-current', 'page');

  const setSidebar = (open) => {
    if (!sidebar || !sidebarToggle || !workspaceMedia.matches) return;
    body.classList.toggle('sidebar-open', open);
    sidebarToggle.setAttribute('aria-expanded', String(open));
    if (open) {
      lastFocused = document.activeElement;
      sidebar.removeAttribute('aria-hidden');
      sidebar.removeAttribute('inert');
      sidebar.setAttribute('role', 'dialog');
      sidebar.setAttribute('aria-modal', 'true');
      workspaceFrame?.setAttribute('inert', '');
      sidebar.querySelector('a, button')?.focus();
    } else {
      workspaceFrame?.removeAttribute('inert');
      if (lastFocused instanceof HTMLElement) lastFocused.focus();
      sidebar.removeAttribute('role');
      sidebar.removeAttribute('aria-modal');
      sidebar.setAttribute('aria-hidden', 'true');
      sidebar.setAttribute('inert', '');
      lastFocused = null;
    }
  };

  const syncSidebarMode = () => {
    if (!sidebar || !sidebarToggle) return;
    if (workspaceMedia.matches) {
      if (!body.classList.contains('sidebar-open')) {
        if (sidebar.contains(document.activeElement)) sidebarToggle.focus();
        workspaceFrame?.removeAttribute('inert');
        sidebar.removeAttribute('role');
        sidebar.removeAttribute('aria-modal');
        sidebar.setAttribute('aria-hidden', 'true');
        sidebar.setAttribute('inert', '');
        sidebarToggle.setAttribute('aria-expanded', 'false');
      }
      return;
    }
    body.classList.remove('sidebar-open');
    sidebar.removeAttribute('aria-hidden');
    sidebar.removeAttribute('inert');
    sidebar.removeAttribute('role');
    sidebar.removeAttribute('aria-modal');
    workspaceFrame?.removeAttribute('inert');
    sidebarToggle.setAttribute('aria-expanded', 'false');
    lastFocused = null;
  };

  syncSidebarMode();
  if (workspaceMedia.addEventListener) workspaceMedia.addEventListener('change', syncSidebarMode);
  else workspaceMedia.addListener(syncSidebarMode);

  sidebarToggle?.addEventListener('click', () => {
    setSidebar(!body.classList.contains('sidebar-open'));
  });
  sidebarClosers.forEach((control) => control.addEventListener('click', () => setSidebar(false)));

  publicToggle?.addEventListener('click', () => {
    const open = !body.classList.contains('public-nav-open');
    body.classList.toggle('public-nav-open', open);
    publicToggle.setAttribute('aria-expanded', String(open));
    if (open) publicNavigation?.querySelector('a')?.focus();
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Tab' && body.classList.contains('sidebar-open') && sidebar) {
      const focusable = [...sidebar.querySelectorAll('a[href], button:not([disabled]), input:not([disabled]), select:not([disabled])')];
      if (!focusable.length) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
      return;
    }
    if (event.key !== 'Escape') return;
    if (body.classList.contains('sidebar-open')) setSidebar(false);
    if (body.classList.contains('public-nav-open')) {
      body.classList.remove('public-nav-open');
      publicToggle?.setAttribute('aria-expanded', 'false');
      publicToggle?.focus();
    }
  });

  document.querySelectorAll('form[data-loading-form], form.filters, form.auth-form').forEach((form) => {
    form.addEventListener('submit', (event) => {
      const confirmMessage = form.getAttribute('data-confirm-message');
      if (confirmMessage && !window.confirm(confirmMessage)) {
        event.preventDefault();
        return;
      }
      form.setAttribute('aria-busy', 'true');
      const button = form.querySelector('button[type="submit"]');
      if (!button) return;
      button.disabled = true;
      button.dataset.originalLabel = button.textContent;
      button.textContent = button.dataset.loadingLabel || 'Working...';
    });
  });

  const oneTimeResult = document.querySelector('[data-replace-history-url]');
  const safeHistoryUrl = oneTimeResult?.getAttribute('data-replace-history-url');
  if (oneTimeResult && safeHistoryUrl) {
    const clearOneTimeSecret = () => {
      oneTimeResult.querySelectorAll('[data-one-time-secret]').forEach((secret) => {
        secret.textContent = 'This one-time value is no longer available.';
      });
      oneTimeResult.querySelectorAll('[data-copy-value]').forEach((button) => {
        button.removeAttribute('data-copy-value');
        button.disabled = true;
        button.textContent = 'Value cleared';
      });
      oneTimeResult.dataset.secretCleared = 'true';
    };

    if (window.history?.replaceState) {
      try {
        window.history.replaceState(null, '', safeHistoryUrl);
      } catch {
        // The no-store response remains usable if history replacement is unavailable.
      }
    }

    window.addEventListener('pagehide', clearOneTimeSecret);
    window.addEventListener('pageshow', (event) => {
      if (event.persisted || oneTimeResult.dataset.secretCleared === 'true') {
        clearOneTimeSecret();
        window.location.replace(safeHistoryUrl);
      }
    });
  }

  const copyValue = async (value) => {
    if (navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(value);
        return true;
      } catch {
        // Continue to the local selection-based fallback.
      }
    }

    if (typeof document.execCommand !== 'function') return false;
    const temporary = document.createElement('textarea');
    temporary.className = 'clipboard-fallback';
    temporary.value = value;
    temporary.setAttribute('readonly', '');
    temporary.setAttribute('aria-label', 'Temporary copy field');
    temporary.setAttribute('tabindex', '-1');
    document.body.appendChild(temporary);
    temporary.select();
    temporary.setSelectionRange(0, temporary.value.length);
    let copied = false;
    try {
      copied = document.execCommand('copy');
    } catch {
      copied = false;
    }
    temporary.value = '';
    temporary.remove();
    return copied;
  };

  const selectSecretForManualCopy = (button) => {
    const secret = button.closest('.secret-value')?.querySelector('[data-one-time-secret]');
    const selection = window.getSelection?.();
    if (!secret || !selection) return false;
    const range = document.createRange();
    range.selectNodeContents(secret);
    selection.removeAllRanges();
    selection.addRange(range);
    return true;
  };

  document.querySelectorAll('[data-copy-value]').forEach((button) => {
    button.addEventListener('click', async () => {
      const value = button.getAttribute('data-copy-value');
      const original = button.textContent;
      if (!value) {
        button.disabled = true;
        button.textContent = 'Value unavailable';
        return;
      }
      const copied = await copyValue(value);
      if (copied) {
        button.textContent = 'Copied';
        button.focus();
      } else if (selectSecretForManualCopy(button)) {
        button.textContent = 'Selected — copy manually';
      } else {
        button.textContent = 'Copy unavailable';
      }
      window.setTimeout(() => {
        if (button.hasAttribute('data-copy-value')) button.textContent = original;
      }, 2400);
    });
  });

  const syncScrollableTables = () => {
    document.querySelectorAll('.table-scroll').forEach((region) => {
      const isScrollable = region.scrollWidth > region.clientWidth + 1;
      if (isScrollable) {
        const caption = region.querySelector('caption')?.textContent.trim();
        region.setAttribute('tabindex', '0');
        region.setAttribute('role', 'region');
        region.setAttribute('aria-label', caption || 'Scrollable data table');
        region.dataset.scrollRegion = 'true';
      } else if (region.dataset.scrollRegion) {
        region.removeAttribute('tabindex');
        region.removeAttribute('role');
        region.removeAttribute('aria-label');
        delete region.dataset.scrollRegion;
      }
    });
  };

  syncScrollableTables();
  window.addEventListener('resize', syncScrollableTables);

  document.querySelectorAll('tr[data-row-href]').forEach((row) => {
    const open = () => {
      const destination = row.getAttribute('data-row-href');
      if (destination) window.location.assign(destination);
    };
    row.addEventListener('click', (event) => {
      if (event.target.closest('a, button, input, select, textarea')) return;
      open();
    });
  });
})();
