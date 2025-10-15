from locust import HttpUser, task, between

class UploadFilesUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def upload_im(self):
        with open("example/QA-01.mp3", "rb") as f:
            files = [("files", ("test.mp3", f, "audio/mp3"))]
            response = self.client.post("/uploadfiles", files=files)
            if response.status_code != 200:
                print(f"Error /uploadfiles: {response.status_code}, {response.text}")

