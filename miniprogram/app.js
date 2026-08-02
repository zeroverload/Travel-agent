const api = require('./utils/api.js');

App({
  globalData: {},
  onLaunch() {
    // 预登录：用 wx.login 的 code 换取 openid，作为用户唯一标识（userId）
    api.wxLogin();
  },
});
