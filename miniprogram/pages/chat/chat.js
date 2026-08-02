const api = require('../../utils/api.js');

// 状态顺序（用于顶部 stepper 高亮）
const STATUS_ORDER = [
  'idle', 'collecting', 'planning', 'negotiating',
  'partial_consensus', 'full_consensus', 'reviewing', 'confirmed', 'closed',
];
const STATUS_LABEL = {
  idle: '待开始', collecting: '收集需求', planning: '生成方案', negotiating: '协商中',
  partial_consensus: '部分共识', full_consensus: '完全共识', reviewing: '待确认', confirmed: '已确认', closed: '已关闭',
};

Page({
  data: {
    steps: ['待开始', '收集需求', '生成方案', '协商中', '部分共识', '完全共识', '待确认', '已确认', '已关闭'],
    statusLabel: '',
    statusIndex: 0,
    messages: [],
    bottomId: 'bottomAnchor',

    participants: [],
    negSummary: '',
    proposalVisible: false,
    proposalText: '',

    v3Review: { show: false, pass: false, text: '' },
    v3Score: { show: false, text: '' },
    v3Mem: { show: false, text: '' },

    inputValue: '',
    busy: false,

    joinVisible: false,
    joinName: '',
    joinMsg: '',

    invited: false,
    sessionId: '',
    clientVersion: 0,
    userId: '',
  },

  onLoad(query) {
    let userId = api.getUserId();
    if (!userId) userId = 'user-' + Date.now();
    api.setUserId(userId);

    if (query && query.session_id) {
      const sid = query.session_id;
      api.setSessionId(sid);
      this.setData({ invited: true, sessionId: sid, userId });
      // 通过分享卡片进入：提示加入会话
      wx.showModal({
        title: '加入行程规划',
        content: '你被邀请加入一个出行规划，请输入昵称后加入。',
        showCancel: false,
        success: () => this.setData({ joinVisible: true }),
      });
    } else {
      this.setData({ userId });
    }
  },

  onShow() {
    // 确保已登录（拿到 openid 作为 userId）
    api.wxLogin().then((uid) => {
      if (uid && !this.data.userId) this.setData({ userId: uid });
    });
  },

  // ---------- 发送消息 ----------
  async send() {
    const txt = (this.data.inputValue || '').trim();
    if (!txt || this.data.busy) return;

    const userId = this.data.userId || await api.wxLogin();
    let sessionId = this.data.sessionId || api.getSessionId();
    let clientVersion = this.data.clientVersion || api.getClientVersion();

    this.pushMessage('user', txt);
    this.setData({ inputValue: '', busy: true });
    wx.showLoading({ title: '思考中', mask: true });

    try {
      let res = await this._postChat(txt, sessionId, userId, clientVersion);
      // 409 版本冲突：用服务器版本号自愈并重试一次（不再要求破坏性刷新）
      if (res.statusCode === 409) {
        const sv = this._serverVersion(res);
        if (sv != null) {
          this._syncVersion(sv);
          res = await this._postChat(txt, sessionId, userId, sv);
        } else {
          wx.showToast({ title: '版本冲突，请重新开始', icon: 'none' });
          return;
        }
      }
      this._handleChat(res, sessionId);
    } catch (e) {
      wx.showToast({ title: '请求失败：' + (e.errMsg || '网络错误'), icon: 'none' });
    } finally {
      wx.hideLoading();
      this.setData({ busy: false });
    }
  },

  _postChat(message, sessionId, userId, version) {
    const body = { message, user_id: userId };
    if (sessionId) body.session_id = sessionId;
    if (version) body.version = version;
    return api.request('/chat', 'POST', body);
  },

  _serverVersion(res) {
    const d = res.data || {};
    if (d.detail && d.detail.server_version != null) return d.detail.server_version;
    if (d.server_version != null) return d.server_version;
    return null;
  },

  _handleChat(res, sessionId) {
    if (res.statusCode !== 200) {
      const detail = (res.data && (res.data.detail || res.data.message)) || ('HTTP ' + res.statusCode);
      wx.showToast({ title: String(detail).slice(0, 60), icon: 'none' });
      return;
    }
    const d = res.data;
    sessionId = d.session_id || sessionId;
    this._syncVersion(d.version);
    this.setData({ sessionId });
    api.setSessionId(sessionId);

    this.pushMessage('ai', d.content || '');

    if (d.status) {
      const idx = STATUS_ORDER.indexOf(String(d.status).toLowerCase());
      this.setData({ statusLabel: STATUS_LABEL[d.status] || d.status, statusIndex: idx >= 0 ? idx : 0 });
    }
    if (d.participants) {
      const arr = Object.keys(d.participants).map((uid) => ({
        uid, name: d.participants[uid].name, active: d.participants[uid].active,
      }));
      this.setData({ participants: arr });
    }
    if (d.negotiation_summary) this.setData({ negSummary: d.negotiation_summary });
    if (d.proposal) {
      const text = typeof d.proposal === 'string' ? d.proposal : JSON.stringify(d.proposal, null, 2);
      this.setData({ proposalVisible: true, proposalText: text });
    }
    // V3 徽章
    if (d.review_approved !== undefined && d.review_approved !== null) {
      this.setData({
        v3Review: { show: true, pass: !!d.review_approved, text: d.review_approved ? '✅ 审查通过' : '❌ 审查未通过' },
      });
    }
    if (d.evaluation_score) {
      this.setData({ v3Score: { show: true, text: `📊 ${d.evaluation_score}/10 (${d.evaluation_grade || ''})` } });
    }
    if (d.long_term_prefilled) {
      this.setData({ v3Mem: { show: true, text: '📚 已参考历史偏好' } });
    }
  },

  _syncVersion(v) {
    if (v == null) return;
    this.setData({ clientVersion: v });
    api.setClientVersion(v);
  },

  pushMessage(role, content) {
    const msgs = this.data.messages.concat([{ role, content }]);
    this.setData({ messages: msgs, bottomId: 'bottomAnchor' });
  },

  onInput(e) {
    this.setData({ inputValue: e.detail.value });
  },

  // ---------- 加入会话 ----------
  openJoin() {
    this.setData({ joinVisible: true });
  },
  closeJoin() {
    this.setData({ joinVisible: false });
  },
  onJoinName(e) { this.setData({ joinName: e.detail.value }); },
  onJoinMsg(e) { this.setData({ joinMsg: e.detail.value }); },
  noop() {},

  async confirmJoin() {
    const name = (this.data.joinName || '').trim() || ('用户' + String(this.data.userId).slice(-4));
    const msg = (this.data.joinMsg || '').trim();
    const sessionId = this.data.sessionId || api.getSessionId();
    const userId = this.data.userId;

    if (!sessionId) {
      wx.showToast({ title: '请先发起一次对话', icon: 'none' });
      return;
    }
    this.setData({ joinVisible: false, busy: true });
    wx.showLoading({ title: '加入中', mask: true });
    try {
      const res = await api.request('/join', 'POST', {
        session_id: sessionId, user_id: userId, display_name: name, message: msg,
      });
      wx.hideLoading();
      if (res.statusCode !== 200) {
        const detail = (res.data && (res.data.detail || res.data.message)) || ('HTTP ' + res.statusCode);
        wx.showToast({ title: String(detail).slice(0, 60), icon: 'none' });
        this.setData({ busy: false });
        return;
      }
      const d = res.data;
      // 关键：同步服务器自增后的版本号（修复原 409 bug）
      this._syncVersion(d.version);
      this.pushMessage('system', d.content || '已加入');

      if (d.status) {
        const idx = STATUS_ORDER.indexOf(String(d.status).toLowerCase());
        this.setData({ statusLabel: STATUS_LABEL[d.status] || d.status, statusIndex: idx >= 0 ? idx : 0 });
      }
      if (d.participants) {
        const arr = Object.keys(d.participants).map((uid) => ({
          uid, name: d.participants[uid].name, active: d.participants[uid].active,
        }));
        this.setData({ participants: arr });
      }
      if (d.negotiation_summary) this.setData({ negSummary: d.negotiation_summary });
      if (d.proposal) {
        const text = typeof d.proposal === 'string' ? d.proposal : JSON.stringify(d.proposal, null, 2);
        this.setData({ proposalVisible: true, proposalText: text });
      }
    } catch (e) {
      wx.hideLoading();
      wx.showToast({ title: '加入失败：' + (e.errMsg || '网络错误'), icon: 'none' });
    } finally {
      this.setData({ busy: false, joinName: '', joinMsg: '' });
    }
  },

  // ---------- 分享邀请（把 session_id 带在卡片 path 里）----------
  onShareAppMessage() {
    const sessionId = this.data.sessionId || api.getSessionId();
    return {
      title: '邀请你一起规划出行 🧳',
      path: '/pages/chat/chat?session_id=' + (sessionId || ''),
    };
  },

  // ---------- 新对话 ----------
  clearChat() {
    api.setSessionId('');
    api.setClientVersion(0);
    this.setData({
      messages: [], sessionId: '', clientVersion: 0,
      participants: [], negSummary: '', proposalVisible: false, proposalText: '',
      v3Review: { show: false, pass: false, text: '' },
      v3Score: { show: false, text: '' },
      v3Mem: { show: false, text: '' },
      statusLabel: '', statusIndex: 0,
    });
    wx.showToast({ title: '已开启新对话', icon: 'none' });
  },
});
