import { Service } from '../models/Service.js';

export async function getAllServices(req, res, next) {
  try {
    const services = await Service.find().populate('availableWorkers', 'name rating reviewsCount specialties');
    res.json({ success: true, services });
  } catch (err) {
    next(err);
  }
}

export async function getServiceById(req, res, next) {
  try {
    const service = await Service.findById(req.params.id).populate('availableWorkers', 'name rating reviewsCount specialties');
    if (!service) return res.status(404).json({ success: false, message: 'Service not found' });
    res.json({ success: true, service });
  } catch (err) {
    next(err);
  }
}
