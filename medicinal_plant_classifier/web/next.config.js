/** @type {import('next').NextConfig} */
const FLASK = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:5000';

const nextConfig = {
  reactStrictMode: true,
  images: {
    remotePatterns: [
      { protocol: 'http', hostname: 'localhost', port: '5000', pathname: '/**' },
    ],
  },
  async rewrites() {
    return [
      { source: '/flask/:path*', destination: `${FLASK}/:path*` },
    ];
  },
};

module.exports = nextConfig;
