/**
 * axios 实例（REST 统一走这里；SSE 对话流是唯一例外，用原生 fetch，见 sse.ts / chat.ts）
 * - baseURL '/api'（vite proxy → http://localhost:8200）
 * - 响应拦截器统一解包 data、归一化错误为 ApiError（契约 §1：错误统一 {code, message}）
 */
import axios from 'axios'
import type { AxiosInstance, AxiosRequestConfig } from 'axios'

/** 业务错误（含后端 {code, message} 与网络层错误） */
export class ApiError extends Error {
  code: number

  constructor(code: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.code = code
  }
}

const instance: AxiosInstance = axios.create({
  baseURL: '/api',
  timeout: 30_000,
})

instance.interceptors.response.use(
  (response) => response.data,
  (error) => {
    const data = error?.response?.data as { code?: number; message?: string } | undefined
    const code = data?.code ?? error?.response?.status ?? 0
    const message = data?.message || error?.message || '网络请求失败'
    return Promise.reject(new ApiError(code, message))
  },
)

/** 拦截器已解包 data，收敛为直接返回业务数据的类型 */
interface HttpClient {
  get<T = unknown>(url: string, config?: AxiosRequestConfig): Promise<T>
  post<T = unknown>(url: string, body?: unknown, config?: AxiosRequestConfig): Promise<T>
  delete<T = unknown>(url: string, config?: AxiosRequestConfig): Promise<T>
}

export const http = instance as unknown as HttpClient
