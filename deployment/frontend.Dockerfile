FROM node:24-bookworm-slim@sha256:57701ab7c5e907b8a28c043c4ae5dad66156fc2016bc05602f07d688cf2c0202 AS build
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci --no-fund --no-audit --ignore-scripts
COPY frontend/ .
RUN npm run build && chmod -R a+rX dist

FROM nginx:stable-alpine@sha256:83cc137be6094da4a311e2882a048eb15d463ff06250f4c05dd611d27468bdce
COPY --chmod=0444 deployment/nginx.conf /etc/nginx/nginx.conf
COPY --from=build /ui/dist/ /srv/
USER nginx
ENTRYPOINT ["nginx","-g","daemon off;"]
