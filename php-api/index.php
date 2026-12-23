<?php
// Small PHP REST API (gateway). The Angular UI talks to this API,
// and this API forwards the request to the Python ML service (Flask).
declare(strict_types=1);

require __DIR__ . '/src/handlers.php';

handle_request();
