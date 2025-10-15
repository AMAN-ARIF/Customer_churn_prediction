export function notFoundHandler(req, res, next) {
  res.status(404).json({ success: false, message: `Not Found: ${req.originalUrl}` });
}

export function errorHandler(err, req, res, next) {
  const statusCode = res.statusCode && res.statusCode !== 200 ? res.statusCode : 500;
  const message = err?.message || 'Internal Server Error';
  const response = { success: false, message };
  if (process.env.NODE_ENV !== 'production' && err?.stack) {
    response.stack = err.stack;
  }
  res.status(statusCode).json(response);
}
