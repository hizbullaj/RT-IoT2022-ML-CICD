FROM php:8.3-cli-alpine
WORKDIR /app
COPY index.php .
COPY src ./src
EXPOSE 8080
# PHP's built-in web server is fine for this course project
CMD ["php", "-S", "0.0.0.0:8080", "index.php"]
