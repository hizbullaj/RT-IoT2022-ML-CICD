<?php
declare(strict_types=1);

function env_or(string $name, string $default): string
{
    $value = getenv($name);
    return ($value === false || $value === '') ? $default : $value;
}

function send_json(int $status, array $body): void
{
    http_response_code($status);
    header('Content-Type: application/json');
    echo json_encode($body);
}

function add_cors_headers(): void
{
    // Comma separated list, e.g. "http://localhost,http://localhost:4200"
    $allowed = array_map('trim', explode(',', env_or('ALLOWED_ORIGINS', 'http://localhost,http://localhost:4200')));
    $origin = $_SERVER['HTTP_ORIGIN'] ?? '';
    if ($origin !== '' && (in_array($origin, $allowed, true) || in_array('*', $allowed, true))) {
        header('Access-Control-Allow-Origin: ' . $origin);
        header('Access-Control-Allow-Headers: Content-Type');
        header('Access-Control-Allow-Methods: GET, POST, OPTIONS');
        header('Vary: Origin');
    }
}

// Forward a request to the Python ML service. Returns [status, body-string].
function forward_to_ml(string $method, string $path, ?string $body = null): array
{
    $url = rtrim(env_or('ML_API_URL', 'http://ml:5000'), '/') . $path;
    $ch = curl_init($url);
    curl_setopt_array($ch, [
        CURLOPT_CUSTOMREQUEST  => $method,
        CURLOPT_RETURNTRANSFER => true,
        CURLOPT_CONNECTTIMEOUT => 3,
        CURLOPT_TIMEOUT        => 15,
        CURLOPT_HTTPHEADER     => ['Content-Type: application/json'],
    ]);
    if ($body !== null) {
        curl_setopt($ch, CURLOPT_POSTFIELDS, $body);
    }
    $response = curl_exec($ch);
    $status = (int) curl_getinfo($ch, CURLINFO_HTTP_CODE);
    curl_close($ch);

    if ($response === false || $status === 0) {
        return [502, json_encode(['error' => 'ML service unreachable'])];
    }
    return [$status, (string) $response];
}

// Decide the answer for a route. Separate from handle_request() so tests can call it.
function route(string $method, string $path, string $rawBody): array
{
    if ($method === 'OPTIONS') {
        return [204, ''];
    }
    if ($method === 'GET' && $path === '/health') {
        [$status, $body] = forward_to_ml('GET', '/health');
        if ($status !== 200) {
            return [$status, $body];
        }
        $ml = json_decode($body, true) ?: [];
        return [200, json_encode(['status' => 'ok', 'gateway' => 'php'] + $ml)];
    }
    if ($method === 'POST' && $path === '/predict') {
        $data = json_decode($rawBody, true);
        if (!is_array($data) || array_is_list($data)) {
            return [400, json_encode(['error' => 'Expected a JSON object'])];
        }
        return forward_to_ml('POST', '/predict', $rawBody);
    }
    if ($path === '/health' || $path === '/predict') {
        return [405, json_encode(['error' => 'Method not allowed'])];
    }
    return [404, json_encode(['error' => 'Not found'])];
}

function handle_request(): void
{
    add_cors_headers();
    $path = parse_url($_SERVER['REQUEST_URI'] ?? '/', PHP_URL_PATH) ?: '/';
    $method = $_SERVER['REQUEST_METHOD'] ?? 'GET';
    [$status, $body] = route($method, $path, (string) file_get_contents('php://input'));
    http_response_code($status);
    if ($body !== '') {
        header('Content-Type: application/json');
        echo $body;
    }
}
