(() => {
  const TOKEN_KEY = 'pp_ocr_auth_token';

  function getAuthToken() {
    try {
      return localStorage.getItem(TOKEN_KEY) || '';
    } catch (_) {
      return '';
    }
  }

  function setAuthToken(token) {
    const value = String(token || '').trim();
    try {
      if (value) localStorage.setItem(TOKEN_KEY, value);
      else localStorage.removeItem(TOKEN_KEY);
    } catch (_) {
      /* 隐私模式下 localStorage 不可用时降级为仅当前页面生效 */
    }
    window.dispatchEvent(new CustomEvent('auth-token-changed', { detail: { token: value } }));
  }

  function authHeaders() {
    const token = getAuthToken();
    return token ? { Authorization: `Bearer ${token}` } : {};
  }

  function authQuery() {
    const token = getAuthToken();
    return token ? `?token=${encodeURIComponent(token)}` : '';
  }

  function initAuthUI() {
    const input = document.getElementById('authToken');
    if (!input) return;
    const panel = document.getElementById('tokenPanel');
    const trigger = document.getElementById('tokenSettingsBtn');
    const btnText = document.getElementById('tokenBtnText');
    const closeBtn = document.getElementById('closeTokenBtn');
    const status = document.getElementById('tokenStatus');
    const saveBtn = document.getElementById('saveTokenBtn');
    const clearBtn = document.getElementById('clearTokenBtn');

    function setStatus(text, cls) {
      if (!status) return;
      status.textContent = text;
      status.className = 'token-status ' + (cls || '');
    }

    function syncTrigger() {
      const active = Boolean(getAuthToken());
      if (btnText) btnText.textContent = active ? 'Token 已设置' : 'Token 未设置';
      if (trigger) trigger.classList.toggle('has-token', active);
      return active;
    }

    function togglePanel(open) {
      if (!panel || !trigger) return;
      const next = open === undefined ? panel.hidden : open;
      panel.hidden = !next;
      trigger.setAttribute('aria-expanded', String(next));
      if (next) input.focus();
    }

    const saved = getAuthToken();
    input.value = saved;
    syncTrigger();
    setStatus(saved ? '已保存 Token' : '未设置 Token', saved ? 'token-on' : '');

    function save() {
      setAuthToken(input.value);
      const active = syncTrigger();
      setStatus(active ? '已保存到本地' : '已清空 Token', active ? 'token-on' : '');
    }

    if (trigger) {
      trigger.addEventListener('click', (ev) => {
        ev.stopPropagation();
        togglePanel();
      });
    }
    if (closeBtn) closeBtn.addEventListener('click', () => togglePanel(false));
    document.addEventListener('click', (ev) => {
      if (panel && !panel.hidden && !panel.contains(ev.target) && trigger && !trigger.contains(ev.target)) {
        togglePanel(false);
      }
    });
    document.addEventListener('keydown', (ev) => {
      if (ev.key === 'Escape' && panel && !panel.hidden) togglePanel(false);
    });
    if (saveBtn) saveBtn.addEventListener('click', save);
    if (clearBtn) clearBtn.addEventListener('click', () => { input.value = ''; save(); });
    input.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter') {
        ev.preventDefault();
        save();
      }
    });
  }

  window.PPOcrAuth = { TOKEN_KEY, getAuthToken, setAuthToken, authHeaders, authQuery, initAuthUI };
  initAuthUI();
})();
