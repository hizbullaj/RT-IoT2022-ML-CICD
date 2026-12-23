<?php
// Tiny test runner (no Composer needed). Run: php php-api/tests/run.php
declare(strict_types=1);
require __DIR__ . '/../src/handlers.php';

$failed = 0;
function check(string $name, bool $ok): void
{
    global $failed;
    echo ($ok ? 'PASS ' : 'FAIL ') . $name . PHP_EOL;
    if (!$ok) { $failed++; }
}

[$s] = route('GET', '/nothing', '');
check('unknown route returns 404', $s === 404);

[$s] = route('DELETE', '/predict', '');
check('wrong method returns 405', $s === 405);

[$s] = route('POST', '/predict', 'not json');
check('invalid JSON returns 400', $s === 400);

[$s] = route('POST', '/predict', '[1,2,3]');
check('JSON list (not object) returns 400', $s === 400);

[$s] = route('OPTIONS', '/predict', '');
check('CORS preflight returns 204', $s === 204);

putenv('ML_API_URL=http://127.0.0.1:1');
[$s] = route('GET', '/health', '');
check('ML service down returns 502', $s === 502);

exit($failed === 0 ? 0 : 1);
