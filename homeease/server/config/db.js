import mongoose from 'mongoose';

export async function connectDB() {
  if (process.env.SKIP_DB === 'true') {
    console.warn('SKIP_DB is true: skipping MongoDB connection for this run');
    return;
  }
  const mongoUri = process.env.MONGODB_URI;
  if (!mongoUri) {
    throw new Error('MONGODB_URI is not set in environment');
  }
  mongoose.set('strictQuery', true);
  await mongoose.connect(mongoUri, {
    dbName: process.env.MONGODB_DB || undefined,
  });
  console.log('MongoDB connected');
}
