import { Router } from 'express';
import { body } from 'express-validator';
import { authMiddleware } from '../middlewares/authMiddleware.js';
import { roleMiddleware } from '../middlewares/roleMiddleware.js';
import { createBooking, getBookingsByUser, updateBookingStatus } from '../controllers/bookingController.js';

const router = Router();

router.post('/',
  authMiddleware,
  [
    body('customerId').isString(),
    body('workerId').isString(),
    body('serviceId').isString(),
    body('date').isString(),
    body('time').isString(),
    body('totalAmount').isFloat({ min: 0 }),
  ],
  createBooking
);

router.get('/:userId', authMiddleware, getBookingsByUser);

router.put('/:id/status', authMiddleware, roleMiddleware('worker', 'admin'), [
  body('status').isIn(['pending', 'confirmed', 'completed', 'cancelled'])
], updateBookingStatus);

export default router;
