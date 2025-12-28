import axios from "axios";

export const summarizeText = async (text, length) => {
  const res = await axios.post("/api/summarize", { text, length });
  return res.data.summary;
};

export const summarizeURL = async (url, length) => {
  const form = new FormData();
  form.append("url", url);
  form.append("length", length);
  const res = await axios.post("/api/summarize-url", form);
  return res.data.summary;
};

// Generic file summarization: supports .pdf, .txt, .docx on the server
export const summarizeFile = async (file, length) => {
  const form = new FormData();
  form.append("file", file);
  form.append("length", length);
  const res = await axios.post("/api/summarize-file", form, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return res.data.summary;
};
