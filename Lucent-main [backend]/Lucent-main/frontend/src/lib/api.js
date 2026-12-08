import axios from "axios";

const API = `${process.env.REACT_APP_BACKEND_URL}/api`;

export const analyzeVideo = async (file, onUploadProgress) => {
  const form = new FormData();
  form.append("file", file);
  const { data } = await axios.post(`${API}/analyze`, form, {
    headers: { "Content-Type": "multipart/form-data" },
    onUploadProgress,
  });
  return data;
};

export const getAnalysis = async (caseId) => {
  const { data } = await axios.get(`${API}/analysis/${caseId}`);
  return data;
};

export const getHealth = async () => {
  const { data } = await axios.get(`${API}/health`);
  return data;
};

export const reportUrl = (caseId) => `${API}/analysis/${caseId}/report`;

export default API;
