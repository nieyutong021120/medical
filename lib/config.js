// 前端 API 基址（唯一来源）：由 NEXT_PUBLIC_API_URL 注入。
// Next 静态导出(output:'export')在构建期把它固化进 JS，改地址后需重新 npm run build。
// 身份走 JWT（Authorization 头），不受同站限制，只需后端 CORS 白名单包含前端来源。
export const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";