# Multi-stage 100% Offline Clinic Intranet Container for MedDictate DE
FROM node:24-alpine AS builder
WORKDIR /app

COPY eval ./eval
COPY web/package.json web/package-lock.json ./web/
COPY web/scripts ./web/scripts
RUN cd web && npm ci

COPY web ./web
RUN cd web && npm run build

FROM nginx:1.27-alpine
COPY deploy/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/web/dist /usr/share/nginx/html

# Mount self-hosted ONNX models at runtime or bake them into web/public/models/ before build:
# docker run -p 8080:80 -v /clinic/models:/usr/share/nginx/html/models:ro meddictate-de
EXPOSE 80
