/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "export", // static export → out/  (FastAPI mounts app/frontend/out at /)
  images: { unoptimized: true },
  trailingSlash: true,
};

export default nextConfig;
