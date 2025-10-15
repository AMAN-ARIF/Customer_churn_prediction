import { validationResult } from 'express-validator';
import { Booking } from '../models/Booking.js';

export async function createBooking(req, res, next) {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) {
      return res.status(400).json({ success: false, errors: errors.array() });
    }
    const { customerId, workerId, serviceId, date, time, totalAmount, address, notes } = req.body;
    const booking = await Booking.create({
      customerId,
      workerId,
      serviceId,
      date,
      time,
      totalAmount,
      address,
      notes,
    });
    res.status(201).json({ success: true, booking });
  } catch (err) {
    next(err);
  }
}

export async function getBookingsByUser(req, res, next) {
  try {
    const { userId } = req.params;
    const bookings = await Booking.find({ $or: [{ customerId: userId }, { workerId: userId }] })
      .populate('customerId', 'name email')
      .populate('workerId', 'name email')
      .populate('serviceId', 'name category basePrice');
    res.json({ success: true, bookings });
  } catch (err) {
    next(err);
  }
}

export async function updateBookingStatus(req, res, next) {
  try {
    const { id } = req.params;
    const { status } = req.body; // expected: pending, confirmed, completed, cancelled
    const allowed = ['pending', 'confirmed', 'completed', 'cancelled'];
    if (!allowed.includes(status)) {
      return res.status(400).json({ success: false, message: 'Invalid status' });
    }
    const booking = await Booking.findByIdAndUpdate(
      id,
      { status },
      { new: true }
    );
    if (!booking) return res.status(404).json({ success: false, message: 'Booking not found' });
    res.json({ success: true, booking });
  } catch (err) {
    next(err);
  }
}
