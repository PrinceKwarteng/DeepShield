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
    form.addEventListener('submit', () => {
      form.setAttribute('aria-busy', 'true');
      const button = form.querySelector('button[type="submit"]');
      if (!button) return;
      button.disabled = true;
      button.dataset.originalLabel = button.textContent;
      button.textContent = button.dataset.loadingLabel || 'Working...';
    });
  });

  document.querySelectorAll('[data-copy-value]').forEach((button) => {
    button.addEventListener('click', async () => {
      const value = button.getAttribute('data-copy-value');
      if (!value || !navigator.clipboard) return;
      const original = button.textContent;
      try {
        await navigator.clipboard.writeText(value);
        button.textContent = 'Copied';
      } catch {
        button.textContent = 'Copy unavailable';
      }
      window.setTimeout(() => { button.textContent = original; }, 1600);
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
