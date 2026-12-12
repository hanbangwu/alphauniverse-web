import { type VercelConfig, routes } from '@vercel/config/v1'

export const config: VercelConfig = {
  rewrites: [routes.rewrite('/api/(.*)', `${process.env.PUBLIC_API_URL}/$1`)]
}
