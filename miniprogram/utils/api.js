// 后端基地址：必须替换为「已 ICP 备案」的 HTTPS 域名，
// 并在微信公众平台 → 开发管理 → 开发设置 → 服务器域名 中
// 把该域名加入 request 合法域名。localhost 不可用。
const API_BASE = 'https://your-domain.example.com';

/**
 * 统一请求封装（替代浏览器 fetch）
 */
function request(path, method, data) {
  return new Promise((resolve, reject) => {
    wx.request({
      url: API_BASE + path,
      method: method || 'POST',
      data: data || {},
      header: { 'Content-Type': 'application/json' },
      success: (res) => resolve(res),
      fail: (err) => reject(err),
    });
  });
}

/**
 * 微信登录：用 wx.login 的 code 换取 openid，作为 userId 持久化。
 * 未配置真实 AppID / 后端未配 WECHAT_APPID 时，降级为本地随机 id。
 */
function wxLogin() {
  const cached = wx.getStorageSync('sta_user');
  if (cached) return Promise.resolve(cached);
  return new Promise((resolve) => {
    wx.login({
      success: async (res) => {
        if (!res.code) { resolve(fallbackUserId()); return; }
        try {
          const r = await request('/wx/login', 'POST', { code: res.code });
          if (r.statusCode === 200 && r.data && r.data.openid) {
            wx.setStorageSync('sta_user', r.data.openid);
            resolve(r.data.openid);
          } else {
            resolve(fallbackUserId());
          }
        } catch (e) {
          resolve(fallbackUserId());
        }
      },
      fail: () => resolve(fallbackUserId()),
    });
  });
}

function fallbackUserId() {
  const id = 'user-' + Date.now();
  wx.setStorageSync('sta_user', id);
  return id;
}

// ---- 会话 / 版本号持久化（替代 sessionStorage，刷新不丢对话）----
const getSessionId = () => wx.getStorageSync('sta_session') || '';
const setSessionId = (id) => wx.setStorageSync('sta_session', id);
const getClientVersion = () => wx.getStorageSync('sta_version') || 0;
const setClientVersion = (v) => wx.setStorageSync('sta_version', v);
const getUserId = () => wx.getStorageSync('sta_user') || '';
const setUserId = (id) => wx.setStorageSync('sta_user', id);

module.exports = {
  API_BASE,
  request,
  wxLogin,
  getSessionId,
  setSessionId,
  getClientVersion,
  setClientVersion,
  getUserId,
  setUserId,
};
