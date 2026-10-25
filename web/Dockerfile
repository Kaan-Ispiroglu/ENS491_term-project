# Web image: builds the single-page app, then serves it with Caddy, which also
# proxies /api/* to the backend. Build from the repository root (the compose
# file does this): docker build -f web/Dockerfile -t researchlens-web .

FROM node:20-alpine AS build
WORKDIR /src/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
# Empty means same-origin: the browser calls /api on the domain Caddy serves.
ARG VITE_API_URL=""
ENV VITE_API_URL=$VITE_API_URL
RUN npm run build

FROM caddy:2-alpine
COPY --from=build /src/web/dist /srv
COPY deploy/Caddyfile /etc/caddy/Caddyfile
